#!/usr/bin/env python3
"""Apply a fully human-adjudicated AMICA component-removal table to a prepared FDT.

The input must be the same full-recording, 1–45 Hz, average-referenced,
microvolt FDT that produced the converged AMICA model. Every native component
must have a completed human decision. No automatic artifact classifier or
amplitude threshold is used. Processing is block-streamed to bound memory.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
AMICA_COMMIT = "2b364cd4a995c057a06409de55f0b8ada8a0f1d8"
ALLOWED_REMOVE_DECISIONS = {
    "clearly ocular",
    "single-electrode and clearly distinguishable",
}
RETAIN_DECISION = "retain as eeg-like or other"
CHUNK_SAMPLES = 250_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_float64_matrix(path: Path, shape: tuple[int, int]) -> np.ndarray:
    values = np.fromfile(path, dtype="<f8")
    expected = math.prod(shape)
    if values.size != expected:
        raise ValueError(f"{path.name}: expected {expected} float64 values, got {values.size}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} contains non-finite values")
    return values.reshape(shape, order="F")


def validate_review_table(path: Path, participant_id: str, n_components: int) -> dict[str, Any]:
    required = {
        "participant_id", "native_component_id", "reviewer", "review_date",
        "decision", "action", "spatial_map_evidence", "spectrum_evidence",
        "timecourse_evidence", "notes",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = sorted(required - set(reader.fieldnames or []))
            raise ValueError(f"Component adjudication CSV lacks columns: {missing}")
        rows = list(reader)
    by_id: dict[int, dict[str, str]] = {}
    for row in rows:
        try:
            component_id = int(str(row.get("native_component_id", "")).strip())
        except ValueError as exc:
            raise ValueError("native_component_id must be a one-based integer") from exc
        if component_id in by_id:
            raise ValueError(f"Duplicate component decision for native ID {component_id}")
        if str(row.get("participant_id", "")).strip() != participant_id:
            raise ValueError(f"Component {component_id}: participant ID mismatch")
        if not str(row.get("reviewer", "")).strip():
            raise ValueError(f"Component {component_id}: reviewer is blank")
        review_date = str(row.get("review_date", "")).strip()
        try:
            date.fromisoformat(review_date)
        except ValueError as exc:
            raise ValueError(f"Component {component_id}: review_date must be ISO YYYY-MM-DD") from exc
        decision = " ".join(str(row.get("decision", "")).strip().lower().split())
        action = str(row.get("action", "")).strip().lower()
        evidence = [
            str(row.get("spatial_map_evidence", "")).strip(),
            str(row.get("spectrum_evidence", "")).strip(),
            str(row.get("timecourse_evidence", "")).strip(),
            str(row.get("notes", "")).strip(),
        ]
        if not any(evidence):
            raise ValueError(f"Component {component_id}: human evidence/notes are required")
        if action == "remove":
            if decision not in ALLOWED_REMOVE_DECISIONS:
                raise ValueError(
                    f"Component {component_id}: removal is allowed only for clearly ocular "
                    "or clearly single-electrode/distinguishable decisions"
                )
        elif action == "retain":
            if decision != RETAIN_DECISION:
                raise ValueError(
                    f"Component {component_id}: retained components must be classified "
                    f"as '{RETAIN_DECISION}'"
                )
        else:
            raise ValueError(f"Component {component_id}: action must be remove or retain; defer is unresolved")
        by_id[component_id] = {
            "decision": decision,
            "action": action,
            "reviewer": str(row["reviewer"]).strip(),
            "review_date": review_date,
        }
    expected_ids = set(range(1, n_components + 1))
    found_ids = set(by_id)
    if found_ids != expected_ids:
        raise ValueError(
            f"Component review must cover native IDs 1..{n_components}; "
            f"missing={sorted(expected_ids-found_ids)}, extra={sorted(found_ids-expected_ids)}"
        )
    removed = sorted(i for i, row in by_id.items() if row["action"] == "remove")
    retained = sorted(i for i, row in by_id.items() if row["action"] == "retain")
    return {
        "n_components": n_components,
        "reviewed_component_count": len(by_id),
        "removed_native_component_ids": removed,
        "retained_native_component_ids": retained,
        "reviewer_count": len({r["reviewer"] for r in by_id.values()}),
        "component_decisions": [
            {"native_component_id": i, **by_id[i]} for i in sorted(by_id)
        ],
    }


def apply_reviewed_components(
    *,
    input_fdt: Path,
    prep_json: Path,
    summary_json: Path,
    amica_dir: Path,
    adjudication_csv: Path,
    output_fdt: Path,
    chunk_samples: int = CHUNK_SAMPLES,
) -> dict[str, Any]:
    if chunk_samples < 1:
        raise ValueError("chunk_samples must be positive")
    prep = json.loads(prep_json.read_text(encoding="utf-8"))
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    participant_id = str(prep.get("participant_id", ""))
    if not participant_id or summary.get("participant_id") != participant_id:
        raise ValueError("Participant ID does not agree across preprocessing and AMICA summary")
    if summary.get("convergence_criteria_met") is not True:
        raise ValueError("AMICA must meet an explicit convergence criterion before cleaning")
    if summary.get("technical_gate_a_complete") is not True:
        raise ValueError("Technical Gate A is incomplete; AMICA cannot enter reviewed preprocessing")
    if summary.get("fit_usable_for_component_review") is not True:
        raise ValueError("AMICA fit is not certified usable for component review")
    if summary.get("full_recording") is not True:
        raise ValueError("Short-window AMICA diagnostics cannot be used for source preprocessing")
    if prep.get("dataset_git_commit") != DATASET_COMMIT or summary.get("dataset_git_commit") != DATASET_COMMIT:
        raise ValueError("Dataset snapshot differs from the pinned source commit")
    if summary.get("upstream_amica_commit") != AMICA_COMMIT:
        raise ValueError("AMICA source differs from the pinned upstream commit")
    if summary.get("amica_input_sha256") != prep.get("amica_input_sha256"):
        raise ValueError("AMICA and preprocessing input hashes disagree")

    n_channels = int(prep.get("n_channels", 0))
    n_samples = int(prep.get("n_samples", 0))
    sfreq = float(prep.get("sampling_rate_hz", 0))
    if n_channels < 1 or n_samples < 1 or sfreq <= 0:
        raise ValueError("Invalid prepared input dimensions or sampling rate")
    if int(summary.get("n_channels", -1)) != n_channels or int(summary.get("n_samples", -1)) != n_samples:
        raise ValueError("AMICA output dimensions do not match preprocessing metadata")
    if float(summary.get("sampling_rate_hz", -1)) != sfreq:
        raise ValueError("AMICA sampling rate does not match preprocessing metadata")
    if prep.get("amica_input_units") != "microV":
        raise ValueError("Prepared AMICA input must be in microvolts")
    if prep.get("reference") != "average EEG reference":
        raise ValueError("Prepared AMICA input must use the documented average EEG reference")
    expected_bytes = n_channels * n_samples * np.dtype("<f4").itemsize
    if input_fdt.stat().st_size != expected_bytes or prep.get("amica_input_bytes") != expected_bytes:
        raise ValueError("Prepared FDT byte count does not match metadata")
    if sha256_file(input_fdt) != prep.get("amica_input_sha256"):
        raise ValueError("Prepared FDT SHA-256 does not match AMICA provenance")

    n_components = int(summary.get("pcakeep", 0))
    if n_components < 1 or n_components > n_channels:
        raise ValueError("Invalid effective AMICA component dimension")
    decisions = validate_review_table(adjudication_csv, participant_id, n_components)
    W = read_float64_matrix(amica_dir / "W", (n_components, n_components))
    S = read_float64_matrix(amica_dir / "S", (n_channels, n_channels))
    mean_values = np.fromfile(amica_dir / "mean", dtype="<f8")
    if mean_values.size != n_channels or not np.isfinite(mean_values).all():
        raise ValueError("AMICA mean vector is missing, malformed, or non-finite")
    mean = mean_values.reshape(n_channels)
    unmixing = W @ S[:n_components, :]
    if unmixing.shape != (n_components, n_channels) or not np.isfinite(unmixing).all():
        raise ValueError("AMICA W/S unmixing matrix has invalid dimensions or values")
    reconstruction = np.linalg.pinv(unmixing)
    if reconstruction.shape != (n_channels, n_components) or not np.isfinite(reconstruction).all():
        raise ValueError("AMICA reconstruction matrix is invalid")
    removed_rows = [i - 1 for i in decisions["removed_native_component_ids"]]

    if output_fdt.resolve() == input_fdt.resolve():
        raise ValueError("Output FDT must not overwrite the AMICA input")
    output_fdt.parent.mkdir(parents=True, exist_ok=True)
    if output_fdt.exists():
        raise FileExistsError(f"Refusing to overwrite {output_fdt}")
    repo_root = Path(__file__).resolve().parents[1]
    if repo_root == output_fdt.resolve() or repo_root in output_fdt.resolve().parents:
        raise ValueError("Keep cleaned FDT outside the public Git worktree")

    fd, temp_name = tempfile.mkstemp(prefix=output_fdt.name + ".", suffix=".tmp", dir=output_fdt.parent)
    os.close(fd)
    temp_fdt = Path(temp_name)
    bytes_per_sample = n_channels * np.dtype("<f4").itemsize
    processed_samples = 0
    try:
        with input_fdt.open("rb") as source, temp_fdt.open("wb") as target:
            while processed_samples < n_samples:
                count = min(chunk_samples, n_samples - processed_samples)
                raw = np.fromfile(source, dtype="<f4", count=n_channels * count)
                if raw.size != n_channels * count:
                    raise ValueError("Unexpected end of prepared FDT while cleaning")
                data = raw.reshape((n_channels, count), order="F").astype(np.float64)
                if not np.isfinite(data).all():
                    raise ValueError(f"Non-finite samples in chunk starting at {processed_samples}")
                activations = unmixing @ (data - mean[:, None])
                if removed_rows:
                    activations[removed_rows, :] = 0.0
                cleaned = reconstruction @ activations + mean[:, None]
                if not np.isfinite(cleaned).all():
                    raise ValueError(f"Non-finite reconstructed samples in chunk starting at {processed_samples}")
                np.asarray(cleaned, dtype="<f4", order="F").ravel(order="F").tofile(target)
                processed_samples += count
        if temp_fdt.stat().st_size != expected_bytes:
            raise ValueError("Cleaned FDT byte count mismatch")
        os.replace(temp_fdt, output_fdt)
    except Exception:
        temp_fdt.unlink(missing_ok=True)
        output_fdt.unlink(missing_ok=True)
        raise

    manifest = {
        "status": "human_reviewed_amica_component_cleaning_applied",
        "participant_id": participant_id,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "convergence_criteria_met": True,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "sampling_rate_hz": sfreq,
        "recording_duration_seconds": n_samples / sfreq,
        "units": "microV",
        "reference": "average EEG reference",
        "input_fdt_sha256": sha256_file(input_fdt),
        "output_cleaned_fdt_sha256": sha256_file(output_fdt),
        "output_bytes": output_fdt.stat().st_size,
        "amica_unmixing_formula": "W @ S[:n_components, :]",
        "reconstruction_formula": "pinv(unmixing) @ retained_activations + mean",
        "zeroed_components": "only native component IDs explicitly marked remove by human reviewers",
        "component_review_csv_sha256": sha256_file(adjudication_csv),
        **decisions,
        "automatic_component_decisions": False,
        "automatic_component_removal": False,
        "residual_epoch_review_complete": False,
        "raw_eeg_included": False,
        "amica_model_arrays_included": False,
        "confirmatory_model_ready": False,
    }
    manifest_path = output_fdt.with_suffix(output_fdt.suffix + ".cleaning_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-fdt", required=True, type=Path)
    parser.add_argument("--prep-json", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--amica-dir", required=True, type=Path)
    parser.add_argument("--adjudication-csv", required=True, type=Path)
    parser.add_argument("--output-fdt", required=True, type=Path)
    parser.add_argument("--chunk-samples", type=int, default=CHUNK_SAMPLES)
    args = parser.parse_args()
    result = apply_reviewed_components(
        input_fdt=args.input_fdt,
        prep_json=args.prep_json,
        summary_json=args.summary_json,
        amica_dir=args.amica_dir,
        adjudication_csv=args.adjudication_csv,
        output_fdt=args.output_fdt,
        chunk_samples=args.chunk_samples,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
