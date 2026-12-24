#!/usr/bin/env python3
"""Prepare one complete, continuous BIDS EEGLAB recording for pinned AMICA.

The source .set may be self-contained (annex-backed) or paired with an external
.fdt. Only the derived float32 AMICA FDT and its metadata are written, always
outside the Git worktree. No filtering, downsampling, epoching, ICA, or manual
artifact decision is hidden in this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import mne
import numpy as np

DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
DATASET_VERSION = "1.0.6"
EXPECTED_CHANNELS = 63
EXPECTED_SFREQ = 1000.0
BLOCK_SAMPLES = 250_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def serialize_amica_fdt_chunk(data_volts: np.ndarray) -> np.ndarray:
    values = np.asarray(data_volts)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("AMICA input block must be a non-empty (channels, samples) matrix")
    if not np.isfinite(values).all():
        raise ValueError("AMICA input block contains non-finite MNE volt values")
    scaled = np.asarray(values * 1e6, dtype="<f4", order="F")
    if not np.isfinite(scaled).all():
        raise ValueError("Microvolt conversion produced non-finite AMICA input")
    return scaled.ravel(order="F")


def read_channels(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    names = [row["name"] for row in rows]
    if len(rows) != EXPECTED_CHANNELS:
        raise ValueError(f"Expected {EXPECTED_CHANNELS} BIDS EEG rows; found {len(rows)}")
    if any(row["type"] != "EEG" for row in rows):
        raise ValueError("The BIDS channels.tsv contains a non-EEG row")
    if any(row["units"] != "microV" for row in rows):
        raise ValueError("The BIDS channels.tsv does not declare every EEG channel as microV")
    if len(set(names)) != EXPECTED_CHANNELS:
        raise ValueError("BIDS channel labels are not unique")
    return names


def prepare(
    set_file: Path,
    sidecar_path: Path,
    channels_path: Path,
    output_dir: Path,
    dataset_root: Path,
    dataset_commit: str,
    participant_id: str | None = None,
) -> dict:
    # Preserve BIDS-facing paths before resolving Git-annex symlinks.
    # The resolved annex object has a hash basename and its parent is not the
    # BIDS eeg directory, so infer IDs and locate paired .fdt files from the
    # original dataset paths, then validate resolved payload locations.
    source_set_path = set_file
    source_set_name = source_set_path.name
    source_fdt_path = source_set_path.with_suffix(".fdt")
    source_fdt_name = source_fdt_path.name
    source_fdt_exists = source_fdt_path.is_file()
    dataset_root = dataset_root.resolve()
    set_file = source_set_path.resolve()
    sidecar_path = sidecar_path.resolve()
    channels_path = channels_path.resolve()
    source_fdt = source_fdt_path.resolve() if source_fdt_exists else None
    sidecar_path_bids_name = sidecar_path.name
    channels_path_bids_name = channels_path.name
    output_dir = output_dir.resolve()
    if participant_id is None:
        match = re.match(r"(sub-\d{3})_task-memory_eeg\.set$", source_set_name)
        if not match:
            raise ValueError("Cannot infer participant ID from source .set filename")
        participant_id = match.group(1)
    if not re.fullmatch(r"sub-\d{3}", participant_id):
        raise ValueError("participant_id must be a BIDS sub-### label")
    if source_set_name != f"{participant_id}_task-memory_eeg.set":
        raise ValueError("Source .set filename does not match participant_id")
    project_root = Path(__file__).resolve().parents[1]
    if output_dir == project_root or project_root in output_dir.parents:
        raise ValueError("Prepared EEG is participant-derived data; write outside Git worktree")
    if project_root in set_file.parents:
        raise ValueError("Original EEGLAB recording must remain outside Git worktree")
    if mne.__version__ != "1.13.2":
        raise RuntimeError(f"Expected MNE 1.13.2, found {mne.__version__}")
    if dataset_commit != DATASET_COMMIT:
        raise ValueError(f"Expected pinned dataset commit {DATASET_COMMIT}")
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    actual_commit = subprocess.run(
        ["git", "-C", str(dataset_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if actual_commit != DATASET_COMMIT:
        raise ValueError(f"Dataset checkout is not pinned commit: {actual_commit}")
    source_paths = [set_file, sidecar_path, channels_path]
    if source_fdt is not None:
        source_paths.append(source_fdt)
    for path in source_paths:
        if not path.is_relative_to(dataset_root):
            raise ValueError(f"Source file outside pinned DataLad dataset: {path}")
        if not path.is_file():
            raise FileNotFoundError(path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    declared_channels = int(sidecar.get("EEGChannelCount", -1))
    sfreq = float(sidecar.get("SamplingFrequency", -1))
    declared_duration = float(sidecar.get("RecordingDuration", -1))
    if declared_channels != EXPECTED_CHANNELS or sfreq != EXPECTED_SFREQ:
        raise ValueError("Unexpected BIDS EEG channel count or sampling frequency")
    if not np.isfinite(declared_duration) or declared_duration <= 0:
        raise ValueError("BIDS RecordingDuration must be finite and positive")

    channel_names = read_channels(channels_path)
    raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose="ERROR")
    try:
        raw.pick("eeg")
        n_channels = len(raw.ch_names)
        n_samples = int(raw.n_times)
        if n_channels != EXPECTED_CHANNELS:
            raise ValueError(f"Expected 63 EEG channels after MNE pick; got {n_channels}")
        if list(raw.ch_names) != channel_names:
            raise ValueError("MNE channel order does not match BIDS channels.tsv")
        if float(raw.info["sfreq"]) != sfreq:
            raise ValueError(f"MNE sampling frequency mismatch: {raw.info['sfreq']}")
        duration = n_samples / sfreq
        if abs(duration - declared_duration) > max(0.002, 1.0 / sfreq):
            raise ValueError("MNE sample count does not match BIDS RecordingDuration")

        raw.filter(l_freq=1.0, h_freq=45.0, picks="eeg", verbose="ERROR")
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
        output_file = output_dir / "amica_preprocessed_input.fdt"
        with output_file.open("wb") as stream:
            for start in range(0, n_samples, BLOCK_SAMPLES):
                stop = min(start + BLOCK_SAMPLES, n_samples)
                volts = raw.get_data(
                    picks="eeg", start=start, stop=stop, verbose="ERROR"
                )
                expected_shape = (n_channels, stop - start)
                if volts.shape != expected_shape:
                    raise ValueError(f"Unexpected data block shape {volts.shape}; expected {expected_shape}")
                serialize_amica_fdt_chunk(volts).tofile(stream)

        expected_bytes = n_channels * n_samples * 4
        if output_file.stat().st_size != expected_bytes:
            raise ValueError(
                f"FDT size mismatch: expected {expected_bytes}, got {output_file.stat().st_size}"
            )
        metadata = {
            "participant_id": participant_id,
            "dataset": "OpenNeuro ds003838",
            "dataset_version": DATASET_VERSION,
            "dataset_git_commit": DATASET_COMMIT,
            "source_set_file": source_set_name,
            "source_set_sha256": sha256_file(set_file),
            "source_data_storage_mode": (
                "external_fdt" if source_fdt is not None else "eeglab_set_self_contained"
            ),
            "source_fdt_file": source_fdt_name if source_fdt is not None else None,
            "source_fdt_sha256": sha256_file(source_fdt) if source_fdt is not None else None,
            "source_channels_tsv_sha256": sha256_file(channels_path),
            "source_sidecar_sha256": sha256_file(sidecar_path),
            "mne_version": mne.__version__,
            "n_channels": n_channels,
            "channel_names": channel_names,
            "sampling_rate_hz": sfreq,
            "n_samples": n_samples,
            "recording_duration_seconds": duration,
            "input_units_from_bids": "microV",
            "mne_data_units": "V",
            "amica_input_units": "microV",
            "mne_to_amica_scale_factor": 1e6,
            "filter": {
                "implementation": "MNE Raw.filter",
                "l_freq_hz": 1.0,
                "h_freq_hz": 45.0,
                "mne_defaults": True,
            },
            "reference": "average EEG reference",
            "reference_channel_count": n_channels,
            "downsampled": False,
            "amica_input_file": output_file.name,
            "amica_input_dtype": "little-endian float32",
            "amica_input_order": (
                "Fortran column-major matrix layout (channels x samples); "
                f"one {n_channels}-channel record per sample; streamed in {BLOCK_SAMPLES}-sample blocks"
            ),
            "amica_input_bytes": output_file.stat().st_size,
            "amica_input_sha256": sha256_file(output_file),
            "purpose": "full-recording source-preprocessing AMICA input; no ICA or artifact decisions made",
            "confirmatory_model_ready": False,
        }
        (output_dir / "amica_preprocessing_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        return metadata
    finally:
        raw.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set-file", required=True, type=Path)
    parser.add_argument("--sidecar-json", required=True, type=Path)
    parser.add_argument("--channels-tsv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--dataset-commit", required=True)
    parser.add_argument("--participant-id")
    args = parser.parse_args()
    metadata = prepare(
        args.set_file, args.sidecar_json, args.channels_tsv, args.output_dir,
        args.dataset_root, args.dataset_commit, args.participant_id,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
