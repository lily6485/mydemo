#!/usr/bin/env python3
"""Prepare the full sub-033 memory recording for the pinned AMICA NSG wrapper.

This uses the project's existing MNE filtering and average-reference path.
The resulting float32 FDT is a participant-derived EEG file: keep it local or
in a de-identified, approved NSG job only. Never commit it or upload it as a
public GitHub Actions artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import mne
import numpy as np


DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
DATASET_VERSION = "1.0.6"
EXPECTED_CHANNELS = 63
EXPECTED_SFREQ = 1000.0
EXPECTED_N_SAMPLES = 8_446_880
EXPECTED_DURATION = 8446.88


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def serialize_amica_fdt_chunk(data_volts: np.ndarray) -> np.ndarray:
    """Serialize a (channels, samples) block for AMICA direct-access records.

    The pinned Fortran reader reads one record containing data_dim channel
    values for each time sample. For a matrix shaped (channels, samples),
    Fortran column-major serialization therefore writes all channels for
    sample 1, then all channels for sample 2, and so on. This is sample-
    interleaved, not one continuous time series per channel.
    """
    values = np.asarray(data_volts)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("AMICA input block must be a non-empty (channels, samples) matrix.")
    if not np.isfinite(values).all():
        raise ValueError("AMICA input block contains non-finite MNE volt values.")
    scaled = np.asarray(values * 1e6, dtype="<f4", order="F")
    if not np.isfinite(scaled).all():
        raise ValueError("Microvolt conversion produced non-finite AMICA input.")
    return scaled.ravel(order="F")


def read_channels(path: Path) -> tuple[list[str], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    names = [row["name"] for row in rows]
    types = [row["type"] for row in rows]
    units = [row["units"] for row in rows]
    if len(rows) != EXPECTED_CHANNELS:
        raise ValueError(f"Expected {EXPECTED_CHANNELS} BIDS EEG rows; found {len(rows)}.")
    if any(value != "EEG" for value in types):
        raise ValueError("The BIDS channels.tsv contains a non-EEG row.")
    if any(value != "microV" for value in units):
        raise ValueError("The BIDS channels.tsv does not declare every EEG channel as microV.")
    if len(set(names)) != EXPECTED_CHANNELS:
        raise ValueError("BIDS channel labels are not unique.")
    return names, units


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-file", required=True, type=Path)
    parser.add_argument("--sidecar-json", required=True, type=Path)
    parser.add_argument("--channels-tsv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--dataset-commit", required=True)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    set_file = args.set_file.resolve()
    sidecar_path = args.sidecar_json.resolve()
    channels_path = args.channels_tsv.resolve()
    source_fdt = set_file.with_suffix(".fdt")
    source_fdt_present = source_fdt.is_file()
    outdir = args.output_dir.resolve()
    project_root = Path(__file__).resolve().parents[1]
    if outdir == project_root or project_root in outdir.parents:
        raise ValueError(
            "Prepared EEG is participant-derived data. Write it outside the Git repository."
        )
    if set_file == project_root or project_root in set_file.parents:
        raise ValueError(
            "The original EEGLAB recording must remain outside the Git repository."
        )

    if mne.__version__ != "1.13.2":
        raise RuntimeError(
            f"Expected the frozen project MNE version 1.13.2, found {mne.__version__}."
        )
    if args.dataset_commit != DATASET_COMMIT:
        raise ValueError(
            f"Requested dataset commit mismatch: expected {DATASET_COMMIT}, got {args.dataset_commit}."
        )
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"DataLad dataset root does not exist: {dataset_root}")
    actual_commit = subprocess.run(
        ["git", "-C", str(dataset_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if actual_commit != DATASET_COMMIT:
        raise ValueError(
            f"DataLad checkout is not the fixed source commit: {actual_commit}."
        )
    source_paths = [set_file, sidecar_path, channels_path]
    if source_fdt_present:
        source_paths.append(source_fdt)
    for source_path in source_paths:
        if not source_path.is_relative_to(dataset_root):
            raise ValueError(f"Source file is outside the pinned DataLad dataset: {source_path}")
    for required in (set_file, sidecar_path, channels_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    # This pinned BIDS snapshot stores the full EEGLAB payload in the annex-backed
    # .set object. There is no adjacent .fdt path in the Git tree. MNE has already
    # read this .set successfully in the prior 120-second diagnostic; the full
    # continuous data are materialized directly from that self-contained object.
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if int(sidecar.get("EEGChannelCount", -1)) != EXPECTED_CHANNELS:
        raise ValueError("BIDS EEGChannelCount is not 63.")
    if float(sidecar.get("SamplingFrequency", -1)) != EXPECTED_SFREQ:
        raise ValueError("BIDS sampling frequency is not 1,000 Hz.")
    if abs(float(sidecar.get("RecordingDuration", -1)) - EXPECTED_DURATION) > 0.002:
        raise ValueError("BIDS recording duration differs from the pinned 8,446.88-s record.")

    channel_names, _ = read_channels(channels_path)

    # Match the repository's existing MNE preprocessing implementation:
    # read EEGLAB with preload, retain EEG channels, FIR filter 1-45 Hz, then
    # average-reference the complete 63-channel EEG montage.
    raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose="ERROR")
    try:
        raw.pick("eeg")
        if len(raw.ch_names) != EXPECTED_CHANNELS:
            raise ValueError(f"Expected 63 EEG channels after MNE pick; got {len(raw.ch_names)}.")
        if list(raw.ch_names) != channel_names:
            raise ValueError("MNE channel order does not exactly match the pinned BIDS channels.tsv.")
        if float(raw.info["sfreq"]) != EXPECTED_SFREQ:
            raise ValueError(f"Unexpected MNE sampling rate: {raw.info['sfreq']}.")
        if raw.n_times != EXPECTED_N_SAMPLES:
            raise ValueError(f"Unexpected sample count: {raw.n_times}.")

        raw.filter(l_freq=1.0, h_freq=45.0, picks="eeg", verbose="ERROR")
        raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")

        # MNE 1.13.2 Raw.get_data has no copy=False argument. Use its public
        # picks/start/stop interface to retrieve one channel/time block at a
        # time, avoiding a second full-recording float64 array.
        if raw.n_times != EXPECTED_N_SAMPLES:
            raise ValueError(f"Unexpected filtered MNE sample count: {raw.n_times}.")

        # BIDS declares the native EEGLAB numbers in microV. MNE exposes EEG
        # physical values in volts. AMICA's pinned wrapper writes raw numeric
        # matrix values without conversion, so convert volts -> microV here.
        # AMICA's pinned Fortran direct-access reader expects one record of 63
        # channel values per time sample. For a (channels, samples) block,
        # Fortran-order flattening writes all channels for sample 1, then all
        # channels for sample 2; do not write one continuous vector per channel.
        output_file = outdir / "amica_preprocessed_input.fdt"
        block_samples = 250_000
        with output_file.open("wb") as stream:
            for start in range(0, EXPECTED_N_SAMPLES, block_samples):
                stop = min(start + block_samples, EXPECTED_N_SAMPLES)
                chunk_volts = raw.get_data(
                    picks="eeg", start=start, stop=stop, verbose="ERROR"
                )
                if chunk_volts.shape != (EXPECTED_CHANNELS, stop - start):
                    raise ValueError(
                        f"Unexpected filtered data block shape {chunk_volts.shape}; "
                        f"expected {(EXPECTED_CHANNELS, stop - start)}."
                    )
                chunk = serialize_amica_fdt_chunk(chunk_volts)
                chunk.tofile(stream)

        expected_bytes = EXPECTED_CHANNELS * EXPECTED_N_SAMPLES * 4
        if output_file.stat().st_size != expected_bytes:
            raise ValueError(
                f"FDT size mismatch: expected {expected_bytes}, got {output_file.stat().st_size}."
            )

        metadata = {
            "participant_id": "sub-033",
            "dataset": "OpenNeuro ds003838",
            "dataset_version": DATASET_VERSION,
            "dataset_git_commit": DATASET_COMMIT,
            "source_set_file": set_file.name,
            "source_set_sha256": sha256_file(set_file),
            "source_data_storage_mode": (
                "external_fdt" if source_fdt_present else "eeglab_set_self_contained"
            ),
            "source_fdt_file": source_fdt.name if source_fdt_present else None,
            "source_fdt_sha256": sha256_file(source_fdt) if source_fdt_present else None,
            "source_channels_tsv_sha256": sha256_file(channels_path),
            "source_sidecar_sha256": sha256_file(sidecar_path),
            "mne_version": mne.__version__,
            "n_channels": EXPECTED_CHANNELS,
            "channel_names": channel_names,
            "sampling_rate_hz": EXPECTED_SFREQ,
            "n_samples": EXPECTED_N_SAMPLES,
            "recording_duration_seconds": EXPECTED_DURATION,
            "input_units_from_bids": "microV",
            "mne_data_units": "V",
            "amica_input_units": "microV",
            "mne_to_amica_scale_factor": 1e6,
            "filter": {
                "implementation": "MNE Raw.filter (same call as project eeg.load_raw_eeg)",
                "l_freq_hz": 1.0,
                "h_freq_hz": 45.0,
                "mne_defaults": True,
            },
            "reference": "average EEG reference",
            "reference_channel_count": EXPECTED_CHANNELS,
            "downsampled": False,
            "amica_input_file": output_file.name,
            "amica_input_dtype": "little-endian float32",
            "amica_input_order": "Fortran column-major matrix layout (channels x samples); one 63-channel record per sample; streamed in 250000-sample blocks",
            "amica_input_bytes": output_file.stat().st_size,
            "amica_input_sha256": sha256_file(output_file),
            "purpose": "full-recording source-preprocessing AMICA input; no ICA or artifact decisions made",
            "confirmatory_model_ready": False,
        }
        metadata_path = outdir / "amica_preprocessing_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metadata, indent=2))
    finally:
        raw.close()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
