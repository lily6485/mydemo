#!/usr/bin/env python3
"""PURSUE continuous-EEG ICA export-only pipeline 20.

No component is automatically removed. The output contains component-level
review derivatives and provenance only; never raw or trial-level EEG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import requests
from scipy.integrate import trapezoid
from scipy.signal import welch
from scipy.stats import kurtosis

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_pursue_eeg_preprocessing import (
    DATA_BASE, INDEX_URL, SOURCE_COMMIT, SCALP,
    add_bipolar_eog_channel, apply_linked_mastoid_reference_to_all_channels,
    classify_channels, download,
)

SEED = 20270101
ICA_L_FREQ = 1.0
ICA_H_FREQ = 30.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")


def source_or_template_montage(raw: mne.io.BaseRaw, channels: list[str]):
    """Use digitized .set positions when valid; otherwise mark 10-20 template."""
    source = raw.get_montage()
    if source is not None:
        pos = source.get_positions().get("ch_pos", {})
        pos_by_key = {str(k).casefold(): v for k, v in pos.items()}
        valid = all(
            ch.casefold() in pos_by_key
            and np.all(np.isfinite(pos_by_key[ch.casefold()]))
            and np.linalg.norm(pos_by_key[ch.casefold()]) > 0
            for ch in channels
        )
        if valid:
            return source, "EEGLAB_imported_channel_locations"
    template = mne.channels.make_standard_montage("colin27_1020")
    pos = template.get_positions()["ch_pos"]
    pos_by_key = {str(k).casefold(): v for k, v in pos.items()}
    missing = [ch for ch in channels if ch.casefold() not in pos_by_key]
    if missing:
        raise ValueError(f"No valid source locations and standard_1020 lacks {missing}")
    return template, "approximate_colin27_1020_template_not_digitized"


def save_topographies(maps: np.ndarray, info: mne.Info, subject: str, out: Path):
    n = maps.shape[1]
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.8 * rows), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.axis("off")
            continue
        mne.viz.plot_topomap(maps[:, k], info, axes=ax, show=False, contours=0)
        ax.set_title(f"IC {k:02d}", fontsize=8)
    fig.suptitle(
        f"{subject} — ICA component maps; channel locations are documented in manifest; "
        "component index only, no automatic artifact decisions",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / f"{subject}_ica_topographies.pdf", bbox_inches="tight")
    plt.close(fig)


def component_diagnostics(sources: np.ndarray, sfreq: float, subject: str,
                          eog: dict[str, np.ndarray], out: Path):
    n_comp, n_samples = sources.shape
    duration = n_samples / sfreq
    seg_start = min(5.0, max(0.0, duration - min(10.0, duration)))
    a = int(seg_start * sfreq)
    b = min(n_samples, a + int(min(10.0, duration) * sfreq))
    decim = max(1, int(round(sfreq / 128.0)))
    freqs, psd = welch(
        sources, fs=sfreq, nperseg=min(n_samples, max(256, int(4 * sfreq))),
        axis=1, scaling="density",
    )
    rows = []
    for ic in range(n_comp):
        row = {
            "subject": subject, "component": ic, "n_samples": n_samples,
            "duration_s": duration,
            "activation_variance": float(np.var(sources[ic])),
            "activation_excess_kurtosis": float(kurtosis(sources[ic], fisher=True, bias=False)),
            "peak_frequency_1_30_hz": float(freqs[(freqs >= 1) & (freqs <= 30)][
                np.argmax(psd[ic, (freqs >= 1) & (freqs <= 30)])
            ]),
        }
        total_mask = (freqs >= 1) & (freqs <= 30)
        total = float(trapezoid(psd[ic, total_mask], freqs[total_mask]))
        row["power_1_30"] = total
        for label, lo, hi in [
            ("delta_1_4", 1, 4), ("theta_4_8", 4, 8),
            ("alpha_8_13", 8, 13), ("beta_13_30", 13, 30),
        ]:
            mask = (freqs >= lo) & (freqs < hi)
            bp = float(trapezoid(psd[ic, mask], freqs[mask])) if mask.sum() > 1 else 0.0
            row[f"relative_{label}_power"] = bp / total if total > 0 else np.nan
        for name, signal in eog.items():
            if len(signal) == n_samples and np.std(signal) > 0 and np.std(sources[ic]) > 0:
                row[f"corr_{name}"] = float(np.corrcoef(sources[ic], signal)[0, 1])
            else:
                row[f"corr_{name}"] = np.nan
        rows.append(row)

    fig, axes = plt.subplots(n_comp, 2, figsize=(12, max(3, 1.7 * n_comp)), squeeze=False)
    times = np.arange(a, b, decim) / sfreq
    for ic in range(n_comp):
        axes[ic, 0].plot(times, sources[ic, a:b:decim], color="black", linewidth=0.55)
        axes[ic, 0].set_ylabel(f"IC {ic:02d}", fontsize=7)
        axes[ic, 0].grid(alpha=0.2)
        axes[ic, 1].plot(freqs, 10 * np.log10(psd[ic] + np.finfo(float).tiny),
                         color="black", linewidth=0.75)
        axes[ic, 1].set_xlim(1, 30)
        axes[ic, 1].grid(alpha=0.2)
        if ic == 0:
            axes[ic, 0].set_title("Continuous activation (fixed segment)", fontsize=8)
            axes[ic, 1].set_title("Welch spectrum (whole recording)", fontsize=8)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.suptitle(f"{subject} — ICA diagnostics; no trial labels or P3 outcomes", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / f"{subject}_ica_activation_spectra.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / f"{subject}_ica_component_metrics.tsv",
                              sep="\t", index=False)


def process_subject(session: requests.Session, store: dict, out_root: Path, seed: int = SEED, channel_classifier=None, max_iter: int = 500) -> dict:
    subject = str(store["path"]).split("/")[0]
    with tempfile.TemporaryDirectory(prefix=f"pursue_ica_{subject}_") as tmp:
        tmp = Path(tmp)
        source = str(store["path"])
        channels_rel = source.replace("_eeg.set", "_channels.tsv")
        sidecar_rel = source.replace("_eeg.set", "_eeg.json")
        set_path = tmp / Path(source).name
        channels_path = tmp / Path(channels_rel).name
        sidecar_path = tmp / Path(sidecar_rel).name
        set_info = download(session, source, set_path)
        channels_info = download(session, channels_rel, channels_path)
        sidecar_info = download(session, sidecar_rel, sidecar_path)
        events_rel = source.replace("_eeg.set", "_events.tsv")
        events_path = tmp / Path(events_rel).name
        events_info = download(session, events_rel, events_path)
        fdt_rel = source[:-4] + ".fdt"
        fdt_info = download(session, fdt_rel, tmp / Path(fdt_rel).name, optional=True)
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
        sfreq = float(sidecar.get("SamplingFrequency", 0))
        if sfreq != 500.0 or abs(raw.info["sfreq"] - sfreq) > 1e-6:
            raise ValueError(f"{subject}: sampling-rate mismatch (raw={raw.info['sfreq']}, BIDS={sfreq})")
        channel_result = (channel_classifier or classify_channels)(raw, channels_path)
        if len(channel_result) == 3:
            scalp, eog_channels, mapping = channel_result
            missing = []
        elif len(channel_result) == 4:
            scalp, eog_channels, mapping, missing = channel_result
        else:
            raise ValueError(f"{subject}: unexpected classify_channels result length {len(channel_result)}")
        raw.set_channel_types({ch: "eog" for ch in eog_channels},
                              on_unit_change="ignore", verbose="ERROR")
        raw = apply_linked_mastoid_reference_to_all_channels(raw, mapping["TP9"], mapping["TP10"])
        raw = add_bipolar_eog_channel(raw, mapping["HEOG_R"], mapping["HEOG_L"], "HEOG_bipolar")
        raw = add_bipolar_eog_channel(raw, mapping["VEOG_L"], mapping["FP2"], "VEOG_bipolar")
        if len(scalp) < 15:
            raise ValueError(f"{subject}: only {len(scalp)} scalp channels; insufficient for ICA export")
        montage, montage_source = source_or_template_montage(raw, scalp)
        # Exclude only long inter-block gaps, not data selected by an outcome or
        # component label. No amplitude-based rejection or ICA component removal.
        event_frame = pd.read_csv(events_path, sep="\t", dtype={"value": str})
        stimulus = event_frame[event_frame["value"].astype(str).str.fullmatch(r"\d{2}")]
        stimulus_onsets = pd.to_numeric(stimulus["onset"], errors="coerce").dropna().to_numpy()
        bad_onsets, bad_durations = [], []
        for left, right in zip(stimulus_onsets[:-1], stimulus_onsets[1:]):
            if right - left > 4.0:
                start, stop = left + 2.0, right - 2.0
                if stop > start:
                    bad_onsets.append(float(start))
                    bad_durations.append(float(stop - start))
        if bad_onsets:
            raw.set_annotations(raw.annotations + mne.Annotations(
                bad_onsets, bad_durations, ["BAD_block_break"] * len(bad_onsets)
            ))
        eeg = raw.copy().pick(scalp)
        eeg.set_montage(montage, match_case=False, on_missing="raise", verbose="ERROR")
        eeg.filter(
            l_freq=ICA_L_FREQ, h_freq=ICA_H_FREQ, method="iir",
            iir_params={"order": 4, "ftype": "butter"},
            phase="zero", picks="eeg", n_jobs=1, verbose="ERROR",
        )
        rank_info = mne.compute_rank(eeg, rank=None, tol="auto", verbose="ERROR")
        rank = int(rank_info.get("eeg", 0))
        if rank < 2:
            raise ValueError(f"{subject}: estimated EEG rank too small: {rank}")
        ica = mne.preprocessing.ICA(
            n_components=rank, method="infomax", fit_params={"extended": True},
            random_state=int(seed), max_iter=int(max_iter), verbose="ERROR",
        )
        ica.fit(eeg, picks="eeg", reject_by_annotation=True, verbose="ERROR")
        sources = ica.get_sources(eeg).get_data()
        maps = ica.get_components()
        subject_dir = out_root / safe_id(subject)
        subject_dir.mkdir(parents=True, exist_ok=True)
        save_topographies(maps, eeg.info.copy(), subject, subject_dir)
        eog_filtered = raw.copy().pick(["HEOG_bipolar", "VEOG_bipolar"])
        eog_filtered.filter(
            l_freq=ICA_L_FREQ, h_freq=ICA_H_FREQ, method="iir",
            iir_params={"order": 4, "ftype": "butter"},
            phase="zero", picks="eog", n_jobs=1, verbose="ERROR",
        )
        eog_data = {
            "HEOG_bipolar": eog_filtered.get_data(picks=["HEOG_bipolar"])[0],
            "VEOG_bipolar": eog_filtered.get_data(picks=["VEOG_bipolar"])[0],
        }
        component_diagnostics(sources, sfreq, subject, eog_data, subject_dir)
        np.savez_compressed(
            subject_dir / f"{subject}_ica_decomposition.npz",
            unmixing_matrix=ica.unmixing_matrix_,
            mixing_matrix=ica.mixing_matrix_,
            pca_components=ica.pca_components_,
            pca_mean=ica.pca_mean_,
            component_maps=maps,
            channel_names=np.asarray(scalp, dtype=str),
        )
        manifest = {
            "subject": subject, "dataset": "PURSUE on007056",
            "source_commit": SOURCE_COMMIT, "source_path": source,
            "source_set_sha256": set_info["sha256"],
            "source_set_bytes": set_info["bytes"],
            "source_channels_sha256": channels_info["sha256"],
            "source_sidecar_sha256": sidecar_info["sha256"],
            "source_events_sha256": events_info["sha256"],
            "source_fdt": fdt_info,
            "sampling_rate_hz": sfreq,
            "raw_channel_count": len(raw.ch_names),
            "ica_channel_names": scalp, "n_ica_channels": len(scalp),
            "missing_planned_scalp_channels": missing,
            "reference": "sample-wise TP9/TP10 arithmetic mean subtracted from all EEG/EOG channels",
            "ica_filter": "4th-order Butterworth IIR, zero-phase, 1–30 Hz; ICA-only copy",
            "continuous_bad_segment_handling": "Only inter-stimulus gaps >4 s are annotated BAD_block_break and excluded from ICA fit; no amplitude-based rejection",
            "analysis_preprocessing_filter": "4th-order Butterworth IIR, zero-phase, 0.1–30 Hz in separate pre-ICA P3 pipeline",
            "ica_method": "MNE Infomax extended=True",
            "random_state": int(seed), "max_iter": int(max_iter),
            "n_iter": int(ica.n_iter_), "fit_reached_max_iter": bool(int(ica.n_iter_) >= int(max_iter)),
            "estimated_eeg_rank": rank, "fit_n_components": int(ica.n_components_),
            "fit_samples": int(eeg.n_times), "fit_duration_s": float(eeg.n_times / sfreq),
            "montage_source": montage_source,
            "montage_warning": (
                "Approximate colin27_1020 template positions; not participant-digitized coordinates"
                if montage_source.startswith("approximate") else
                "Positions imported from EEGLAB .set; verify acquisition provenance"
            ),
            "ica_exclusion": "none; export-only",
            "component_decisions": "none; AI/human review not yet performed",
            "software": {"mne": mne.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "decomposition_sha256": sha256(subject_dir / f"{subject}_ica_decomposition.npz"),
        }
        (subject_dir / f"{subject}_ica_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        del raw, eeg, ica, sources
        return {
            "subject": subject, "status": "PASS", "n_ica_channels": len(scalp),
            "n_components": int(maps.shape[1]), "estimated_rank": rank,
            "missing_planned_scalp_channels": json.dumps(missing),
            "montage_source": montage_source,
            "decomposition_sha256": manifest["decomposition_sha256"],
            "n_iter": manifest["n_iter"], "fit_reached_max_iter": manifest["fit_reached_max_iter"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-subjects", type=int, default=2)
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "CogSci2027-PURSUE-ICA-export-20/1.0"})
    index = session.get(INDEX_URL, timeout=(20, 120)).json()
    if index.get("source_commit") != SOURCE_COMMIT:
        raise ValueError(f"Unexpected source commit {index.get('source_commit')}")
    stores = sorted(
        index.get("stores", []),
        key=lambda x: (
            not str(x.get("path", "")).startswith("sub-1083/"),
            str(x.get("path", "")),
        ),
    )
    if len(stores) != 286:
        raise ValueError(f"Expected 286 indexed stores, found {len(stores)}")
    rows, errors = [], []
    for store in stores:
        subject = str(store["path"]).split("/")[0]
        if args.max_subjects and len(rows) >= args.max_subjects:
            break
        try:
            # Event audit determines whether the participant has a complete 5x40 sequence.
            event_rel = str(store["path"]).replace("_eeg.set", "_events.tsv")
            with tempfile.TemporaryDirectory(prefix="pursue_ica_events_") as tmp:
                event_path = Path(tmp) / Path(event_rel).name
                download(session, event_rel, event_path)
                from scripts.audit_bids_events import summarize_events
                _, _, _, event_rows = summarize_events(event_path, "pursue")
                formal = pd.DataFrame(event_rows)
                formal = formal.loc[~formal["candidate_initial_segment_event"].astype(bool)]
                counts = formal.groupby("candidate_block_index_from_digit1_runs").size()
                if len(formal) != 200 or len(counts) != 5 or not np.all(counts.to_numpy() == 40):
                    continue
            print(f"[ICA export] {subject}", flush=True)
            rows.append(process_subject(session, store, args.output_dir))
            time.sleep(args.sleep_seconds)
        except Exception as exc:
            errors.append({"subject": subject, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[ICA export] ERROR {subject}: {type(exc).__name__}: {exc}", flush=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "pursue_ica_export_qc.tsv", sep="\t", index=False)
    report = {
        "experiment_name": "PURSUE continuous-EEG ICA export-only 20",
        "status": "PASS" if rows and not errors else "FAIL",
        "mode": "smoke" if args.max_subjects else "full",
        "source_commit": SOURCE_COMMIT,
        "code_commit": os.environ.get("GITHUB_SHA", "local"),
        "n_exported_subjects": len(rows), "n_errors": len(errors),
        "errors": errors, "subjects": rows,
        "raw_or_trial_level_eeg_uploaded": False,
        "automatic_component_exclusion": False,
        "ai_triage_performed": False,
        "human_review_gate": "OPEN; two independent human reviewers and separate adjudication still required",
        "interpretation": "ICA component exports are QC derivatives; no neural/artifact labels or study conclusions are implied.",
    }
    (args.output_dir / "pursue_ica_export_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "errors"}, indent=2), flush=True)
    if errors or not rows:
        raise SystemExit("PURSUE ICA export failed; see report")


if __name__ == "__main__":
    main()
