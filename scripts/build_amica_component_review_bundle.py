#!/usr/bin/env python3
"""Build a private, human-only component adjudication packet from converged AMICA.

The PDF contains component topographies, activation spectra and representative
activation snippets. The CSV deliberately leaves all decisions blank. No
component is accepted/rejected automatically and no raw EEG/FDT/model arrays
are copied into the review output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import mne
import numpy as np
from scipy.signal import welch

EXPECTED_DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
EXPECTED_AMICA_COMMIT = "2b364cd4a995c057a06409de55f0b8ada8a0f1d8"
CHUNK_SECONDS_FOR_SPECTRUM = 10.0
DISPLAY_TIME_SECONDS = 5.0
MAX_DISPLAY_RATE_HZ = 200.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_matrix(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    values = np.fromfile(path, dtype="<f8")
    expected = int(np.prod(shape))
    if values.size != expected:
        raise ValueError(f"{path.name}: expected {expected} float64 values, got {values.size}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name} contains non-finite values")
    return values.reshape(shape, order="F")


def montage_info(channel_names: list[str], sfreq: float, set_file: Path | None):
    info = None
    if set_file is not None:
        raw = mne.io.read_raw_eeglab(str(set_file), preload=False, verbose="ERROR")
        try:
            raw.pick("eeg")
            if list(raw.ch_names) != channel_names:
                raise ValueError("EEGLAB channel order does not match preprocessing metadata")
            if float(raw.info["sfreq"]) != sfreq:
                raise ValueError("EEGLAB sampling frequency differs from AMICA input")
            montage = raw.get_montage()
            if montage is not None:
                positions = montage.get_positions()["ch_pos"]
                if all(name in positions and np.isfinite(positions[name]).all() for name in channel_names):
                    info = raw.info.copy()
        finally:
            raw.close()
    if info is None:
        montage = mne.channels.make_standard_montage("standard_1005")
        missing = [name for name in channel_names if name not in montage.ch_names]
        if missing:
            raise ValueError(
                "No usable EEGLAB sensor coordinates and standard_1005 lacks channels: "
                + ", ".join(missing)
            )
        info = mne.create_info(channel_names, sfreq=sfreq, ch_types=["eeg"] * len(channel_names))
        info.set_montage(montage, match_case=False, on_missing="raise")
    return info


def selected_windows(n_samples: int, sfreq: float) -> list[tuple[str, int, int]]:
    window = min(int(CHUNK_SECONDS_FOR_SPECTRUM * sfreq), n_samples // 3)
    if window < int(1.0 * sfreq):
        raise ValueError("Full recording is too short for representative component spectra")
    starts = [
        0,
        max(0, (n_samples - window) // 2),
        max(0, n_samples - window),
    ]
    labels = ("start", "middle", "end")
    windows = []
    for label, start in zip(labels, starts):
        stop = start + window
        if stop > n_samples:
            raise ValueError("Representative activation window extends beyond the FDT")
        windows.append((label, start, stop))
    return windows


def compute_activations(
    fdt: Path,
    n_channels: int,
    n_samples: int,
    sfreq: float,
    mean: np.ndarray,
    sphere: np.ndarray,
    unmixing: np.ndarray,
):
    windows = selected_windows(n_samples, sfreq)
    mixed = unmixing @ sphere[: unmixing.shape[0], :]
    if mixed.shape != (unmixing.shape[0], n_channels):
        raise ValueError("AMICA unmixing/sphering dimensions are inconsistent")
    activations = {}
    bytes_per_sample = n_channels * np.dtype("<f4").itemsize
    for label, start, stop in windows:
        count = n_channels * (stop - start)
        raw = np.fromfile(
            fdt,
            dtype="<f4",
            count=count,
            offset=start * bytes_per_sample,
        )
        if raw.size != count:
            raise ValueError(f"Short FDT read in {label} window")
        data = raw.reshape((n_channels, stop - start), order="F").astype(np.float64)
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite samples in {label} FDT window")
        activations[label] = mixed @ (data - mean[:, None])
    return activations, windows, mixed


def create_review_bundle(
    *,
    participant_id: str,
    fdt: Path,
    channels_tsv: Path,
    amica_dir: Path,
    summary_path: Path,
    prep_metadata_path: Path,
    output_dir: Path,
    set_file: Path | None = None,
) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    prep = json.loads(prep_metadata_path.read_text(encoding="utf-8"))
    if summary.get("convergence_criteria_met") is not True:
        raise ValueError("AMICA must meet an explicit convergence criterion before component review")
    if summary.get("technical_gate_a_complete") is not True:
        raise ValueError("Technical Gate A is incomplete; AMICA is not eligible for human component adjudication")
    if summary.get("fit_usable_for_component_review") is not True:
        raise ValueError("AMICA fit is not certified usable for component review")
    if summary.get("full_recording") is not True:
        raise ValueError("Short-window AMICA diagnostics are not eligible for component review")
    if summary.get("participant_id") != participant_id or prep.get("participant_id") != participant_id:
        raise ValueError("Participant IDs do not agree across AMICA and preprocessing provenance")
    if summary.get("dataset_git_commit") != EXPECTED_DATASET_COMMIT:
        raise ValueError("Dataset snapshot does not match the pinned commit")
    if summary.get("upstream_amica_commit") != EXPECTED_AMICA_COMMIT:
        raise ValueError("AMICA source does not match the pinned upstream commit")
    if summary.get("amica_input_sha256") != prep.get("amica_input_sha256"):
        raise ValueError("AMICA input hash differs from preprocessing manifest")
    if fdt.stat().st_size != int(prep["amica_input_bytes"]):
        raise ValueError("Prepared FDT byte count does not match the preprocessing manifest")
    if sha256_file(fdt) != prep["amica_input_sha256"]:
        raise ValueError("Prepared FDT SHA-256 does not match the preprocessing manifest")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite review output {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    with channels_tsv.open("r", encoding="utf-8-sig", newline="") as stream:
        channel_rows = list(csv.DictReader(stream, delimiter="\t"))
    channel_names_from_bids = [str(row["name"]) for row in channel_rows]
    if any(str(row.get("type")) != "EEG" or str(row.get("units")) != "microV" for row in channel_rows):
        raise ValueError("channels.tsv must declare every row as EEG in microV")
    channel_names = [str(x) for x in prep["channel_names"]]
    if channel_names_from_bids != channel_names:
        raise ValueError("channels.tsv order differs from AMICA preprocessing metadata")
    n_channels = int(prep["n_channels"])
    n_samples = int(prep["n_samples"])
    sfreq = float(prep["sampling_rate_hz"])
    if n_channels != len(channel_names) or len(set(channel_names)) != n_channels:
        raise ValueError("Preprocessing channel names/count are inconsistent")
    if int(summary["n_channels"]) != n_channels or int(summary["n_samples"]) != n_samples:
        raise ValueError("AMICA summary dimensions disagree with preprocessing metadata")
    if float(summary["sampling_rate_hz"]) != sfreq:
        raise ValueError("AMICA summary sampling rate differs from preprocessing metadata")
    n_components = int(summary["pcakeep"])
    if n_components < 1 or n_components > n_channels:
        raise ValueError("Invalid effective AMICA component count")
    w = read_matrix(amica_dir / "W", (n_components, n_components))
    sphere = read_matrix(amica_dir / "S", (n_channels, n_channels))
    mean = read_matrix(amica_dir / "mean", (n_channels, 1)).reshape(n_channels)
    mixing = np.linalg.pinv(w @ sphere[:n_components, :])
    if mixing.shape != (n_channels, n_components) or not np.isfinite(mixing).all():
        raise ValueError("Could not derive finite data-space AMICA component maps")
    norms = np.linalg.norm(mixing, axis=0)
    if np.any(norms <= 0):
        raise ValueError("AMICA contains a zero-norm component map")
    maps = mixing / norms[None, :]

    activations, windows, _ = compute_activations(
        fdt, n_channels, n_samples, sfreq, mean, sphere, w
    )
    spectral_data = np.concatenate(list(activations.values()), axis=1)
    nperseg = min(2048, spectral_data.shape[1])
    frequencies, psd = welch(
        spectral_data, fs=sfreq, nperseg=nperseg, axis=-1,
        noverlap=nperseg // 2, scaling="density",
    )
    freq_mask = (frequencies >= 1.0) & (frequencies <= 45.0)
    if int(freq_mask.sum()) < 2:
        raise ValueError("Insufficient bins for the 1–45 Hz component spectra")
    psd_db = 10.0 * np.log10(np.maximum(psd[:, freq_mask], np.finfo(float).tiny))
    freq_plot = frequencies[freq_mask]

    info = montage_info(channel_names, sfreq, set_file)
    middle_start = windows[1][1]
    middle_activation = activations["middle"]
    display_samples = min(int(DISPLAY_TIME_SECONDS * sfreq), middle_activation.shape[1])
    stride = max(1, int(round(sfreq / MAX_DISPLAY_RATE_HZ)))
    times = (np.arange(0, display_samples, stride) / sfreq)
    pdf_path = output_dir / "component_review.pdf"
    with PdfPages(pdf_path) as pdf:
        for component in range(n_components):
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(
                f"{participant_id} — native AMICA component {component + 1:02d}",
                fontsize=14,
            )
            vmax = float(np.max(np.abs(maps[:, component])))
            if not np.isfinite(vmax) or vmax <= 0:
                plt.close(fig)
                raise ValueError(f"Invalid topography for component {component + 1}")
            image, _ = mne.viz.plot_topomap(
                maps[:, component], info, axes=axes[0], show=False,
                cmap="RdBu_r", vlim=(-vmax, vmax), contours=6,
            )
            axes[0].set_title("Data-space mixing map (normalized)")
            fig.colorbar(image, ax=axes[0], shrink=0.7)

            axes[1].plot(freq_plot, psd_db[component], linewidth=1.2)
            axes[1].set_xlim(1, 45)
            axes[1].set_xlabel("Frequency (Hz)")
            axes[1].set_ylabel("Power spectral density (dB)")
            axes[1].set_title("Activation spectrum (start/middle/end windows)")
            axes[1].grid(True, alpha=0.25)

            series = middle_activation[component, :display_samples:stride]
            axes[2].plot(times, series, linewidth=0.7)
            axes[2].set_xlabel("Seconds within middle review window")
            axes[2].set_ylabel("Activation (arbitrary AMICA units)")
            axes[2].set_title("Activation time course (middle window)")
            axes[2].grid(True, alpha=0.25)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    csv_path = output_dir / "component_adjudication_template.csv"
    fields = [
        "participant_id", "native_component_id", "reviewer", "review_date",
        "decision", "action", "spatial_map_evidence", "spectrum_evidence",
        "timecourse_evidence", "notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for component in range(n_components):
            writer.writerow({
                "participant_id": participant_id,
                "native_component_id": component + 1,
                "reviewer": "",
                "review_date": "",
                "decision": "",
                "action": "",
                "spatial_map_evidence": "",
                "spectrum_evidence": "",
                "timecourse_evidence": "",
                "notes": "",
            })

    manifest = {
        "status": "human_component_review_required_no_automatic_decisions",
        "participant_id": participant_id,
        "dataset_git_commit": summary["dataset_git_commit"],
        "upstream_amica_commit": summary["upstream_amica_commit"],
        "amica_input_sha256": summary["amica_input_sha256"],
        "n_channels": n_channels,
        "n_samples": n_samples,
        "recording_duration_seconds": summary["recording_duration_seconds"],
        "effective_components": n_components,
        "native_component_id_order": "one-based original W-file column order; no sorting or renumbering",
        "component_map_formula": "pinv(W @ S[:n_components, :]); normalized column-wise for display",
        "spectral_windows": [
            {"label": label, "start_sample": start, "stop_sample": stop}
            for label, start, stop in windows
        ],
        "raw_fdt_transferred": False,
        "amica_fit_arrays_transferred": False,
        "automatic_component_decisions": False,
        "component_removal_performed": False,
        "pdf_sha256": sha256_file(pdf_path),
        "csv_sha256": sha256_file(csv_path),
    }
    (output_dir / "review_packet_metadata.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    readme = [
        f"# Human component adjudication packet — {participant_id}",
        "",
        "**This packet contains no automatic keep/remove decisions.** All blank decisions must be completed by a human reviewer. No component has been removed.",
        "",
        f"- Full continuous recording: {summary['recording_duration_seconds']:.2f} seconds.",
        f"- Effective AMICA components: {n_components}. Native IDs preserve the original W-file order.",
        "- Each page contains the data-space mixing map, activation spectrum from start/middle/end windows, and a representative middle-window activation time course.",
        "- Spectra use three 10-second windows sampled from the start, middle and end of the complete recording.",
        "- The topographies use the source EEGLAB montage when available, otherwise the standard_1005 montage.",
        "- Decisions must follow docs/MANUAL_PREPROCESSING_REVIEW_PROTOCOL.md: only clearly ocular or clearly single-electrode-and-distinguishable components may be removed; uncertain components remain unresolved.",
        "- This PDF is a review aid, not a component classifier or automatic cleaning output.",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant-id", required=True)
    parser.add_argument("--fdt", required=True, type=Path)
    parser.add_argument("--channels-tsv", required=True, type=Path)
    parser.add_argument("--set-file", type=Path)
    parser.add_argument("--amica-dir", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--prep-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = create_review_bundle(
        participant_id=args.participant_id,
        fdt=args.fdt,
        channels_tsv=args.channels_tsv,
        set_file=args.set_file,
        amica_dir=args.amica_dir,
        summary_path=args.summary_json,
        prep_metadata_path=args.prep_json,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
