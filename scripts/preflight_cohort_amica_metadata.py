#!/usr/bin/env python3
"""Metadata-only preflight of every EEG-eligible participant in pinned ds003838.

This deliberately does not materialize any annex-backed EEG payload. It checks
BIDS metadata and Git-annex pointers only; it is not an EEG quality or AMICA fit.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
EXPECTED_CANDIDATES = 65
EXPECTED_CHANNELS = 63
EXPECTED_SFREQ = 1000.0


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=check, capture_output=True, text=True,
    )


def tracked(root: Path, relpath: str) -> bool:
    return git(root, "cat-file", "-e", f"HEAD:{relpath}", check=False).returncode == 0


def annex_key(root: Path, relpath: str) -> str | None:
    result = git(root, "annex", "lookupkey", relpath, check=False)
    if result.returncode:
        return None
    key = result.stdout.strip()
    return key or None


def inspect_participant(root: Path, participant_id: str) -> dict:
    eeg = root / participant_id / "eeg"
    stem = f"{participant_id}_task-memory_eeg"
    set_rel = f"{participant_id}/eeg/{stem}.set"
    json_rel = f"{participant_id}/eeg/{stem}.json"
    channels_rel = f"{participant_id}/eeg/{participant_id}_task-memory_channels.tsv"
    fdt_rel = f"{participant_id}/eeg/{stem}.fdt"
    sidecar_path, channels_path = root / json_rel, root / channels_rel
    set_path, fdt_path = root / set_rel, root / fdt_rel

    errors: list[str] = []
    if not tracked(root, set_rel) or not (set_path.exists() or set_path.is_symlink()):
        errors.append("missing_set_git_pointer")
    key = annex_key(root, set_rel)
    if key is None:
        errors.append("missing_set_annex_key")
    if not tracked(root, json_rel) or not sidecar_path.is_file():
        errors.append("missing_eeg_json")
    if not tracked(root, channels_rel) or not channels_path.is_file():
        errors.append("missing_channels_tsv")

    sidecar = {}
    channel_rows: list[dict[str, str]] = []
    if sidecar_path.is_file():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if channels_path.is_file():
        channel_rows = read_tsv(channels_path)

    n_channels = int(sidecar.get("EEGChannelCount", -1))
    sfreq = float(sidecar.get("SamplingFrequency", -1))
    duration = float(sidecar.get("RecordingDuration", float("nan")))
    if n_channels != EXPECTED_CHANNELS:
        errors.append(f"sidecar_channel_count_{n_channels}")
    if sfreq != EXPECTED_SFREQ:
        errors.append(f"sampling_frequency_{sfreq}")
    if not math.isfinite(duration) or duration <= 0:
        errors.append("invalid_recording_duration")
        n_samples = None
    else:
        n_samples = int(round(duration * sfreq))
        if abs(n_samples / sfreq - duration) > 1.0 / sfreq:
            errors.append("duration_not_sample_aligned")
    names = [row.get("name", "") for row in channel_rows]
    if len(channel_rows) != EXPECTED_CHANNELS:
        errors.append(f"channels_tsv_rows_{len(channel_rows)}")
    if len(set(names)) != len(names):
        errors.append("duplicate_channel_names")
    if any(row.get("type") != "EEG" for row in channel_rows):
        errors.append("non_EEG_channel_row")
    if any(row.get("units") != "microV" for row in channel_rows):
        errors.append("channel_units_not_microV")

    fdt_in_git_tree = tracked(root, fdt_rel)
    fdt_materialized = fdt_path.exists() or fdt_path.is_symlink()
    return {
        "participant_id": participant_id,
        "valid": not errors,
        "errors": errors,
        "n_channels": n_channels,
        "sampling_rate_hz": sfreq,
        "recording_duration_seconds": duration if math.isfinite(duration) else None,
        "n_samples": n_samples,
        "estimated_amica_fdt_bytes": n_channels * n_samples * 4 if n_samples else None,
        "set_git_pointer_present": tracked(root, set_rel),
        "set_annex_key_present": key is not None,
        "set_annex_key_sha256_prefix": key[:24] if key else None,
        "sidecar_sha256": sha256(sidecar_path) if sidecar_path.is_file() else None,
        "channels_tsv_sha256": sha256(channels_path) if channels_path.is_file() else None,
        "independent_fdt_in_git_tree": fdt_in_git_tree,
        "independent_fdt_materialized": fdt_materialized,
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--expected-commit", default=DATASET_COMMIT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    commit = git(root, "rev-parse", "HEAD").stdout.strip()
    if args.expected_commit != DATASET_COMMIT or commit != DATASET_COMMIT:
        raise SystemExit(f"Dataset commit mismatch: {commit}")

    participants_path = root / "participants.tsv"
    if not participants_path.is_file():
        raise FileNotFoundError(participants_path)
    candidates = [
        row["participant_id"].strip()
        for row in read_tsv(participants_path)
        if row.get("EEG_excluded", "").strip().lower() != "yes"
    ]
    if len(candidates) != len(set(candidates)):
        raise SystemExit("Duplicate participant IDs in participants.tsv")
    if any(not re.fullmatch(r"sub-\\d{3}", x) for x in candidates):
        raise SystemExit("Invalid BIDS participant ID in participants.tsv")

    records = [inspect_participant(root, participant) for participant in candidates]
    invalid = [x for x in records if not x["valid"]]
    report = {
        "dataset": "OpenNeuro ds003838",
        "dataset_version": "1.0.6",
        "dataset_git_commit": commit,
        "inspection_scope": "EEG-eligible task-memory BIDS metadata and Git-annex pointers only",
        "raw_eeg_payloads_materialized": False,
        "network_features_computed": False,
        "amica_fits_computed": False,
        "primary_64_vs_sensitivity_sub094_designation_checked": False,
        "eeg_eligible_candidate_count": len(candidates),
        "expected_candidate_count": EXPECTED_CANDIDATES,
        "valid_candidate_count": len(records) - len(invalid),
        "invalid_candidate_count": len(invalid),
        "all_candidates_have_63_EEG_channels": all(x["n_channels"] == EXPECTED_CHANNELS for x in records),
        "all_candidates_have_1000_Hz_sampling": all(x["sampling_rate_hz"] == EXPECTED_SFREQ for x in records),
        "independent_fdt_git_tree_count": sum(bool(x["independent_fdt_in_git_tree"]) for x in records),
        "independent_fdt_materialized_count": sum(bool(x["independent_fdt_materialized"]) for x in records),
        "valid": len(candidates) == EXPECTED_CANDIDATES and not invalid,
        "participants": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "participants"}, indent=2))
    for row in invalid:
        print("INVALID_PARTICIPANT=" + json.dumps(row, ensure_ascii=False))
    if not report["valid"]:
        return 1
    print("COHORT_METADATA_PREFLIGHT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
