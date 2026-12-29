#!/usr/bin/env python3
"""PURSUE source-faithful EEG preprocessing for the locked independent validation.

This creates a pre-ICA, unreviewed 300–600 ms P3 trial table. It preserves
numeric stimulus-category indices and never assigns literal A–E identities.
No ERP/model parameter is fitted or tuned on PURSUE in this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Make `python scripts/run_pursue_eeg_preprocessing.py` work from a clean checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import requests

from scripts.audit_bids_events import summarize_events
from scripts.sequence_identifiability import (
    BINARY_NAMES,
    CATEGORICAL_NAMES,
    build_predictions,
)

INDEX_URL = "https://zarr.nemar.org/on007056/zarr/index.json"
DATA_BASE = "https://data.nemar.org/on007056/v1.0.0"
SOURCE_COMMIT = "e23b1711983de2561c7dc40cc2736ed346a8d651"
TARGET_CODES = set(range(11, 56))
# Frozen cohort-wide intersection of scalp electrodes present in all 286
# PURSUE recordings (metadata audit: mydemo run 52484434460). This keeps the
# primary Cz/Pz ROI unchanged and avoids interpolation or electrode relabeling.
SCALP = [
    "FP1", "F7", "F3", "Fz", "F4", "F8", "FP2",
    "C3", "Cz", "C4", "P7", "P3", "Pz", "P4", "P8", "O1", "O2",
]


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def canonical_channel(name: str) -> str:
    key = norm(name)
    aliases = {
        "mastoidl": "tp9", "mastoidleft": "tp9", "leftmastoid": "tp9",
        "mastoidr": "tp10", "mastoidright": "tp10", "rightmastoid": "tp10",
    }
    return aliases.get(key, key)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(session: requests.Session, relative_path: str, dest: Path, optional: bool = False) -> dict[str, Any]:
    url = f"{DATA_BASE}/{relative_path}"
    response = session.get(url, stream=True, timeout=(30, 180), allow_redirects=True)
    if optional and response.status_code == 404:
        return {"available": False, "url": url, "status": 404}
    response.raise_for_status()
    size = 0
    with dest.open("wb") as stream:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                stream.write(chunk)
                size += len(chunk)
    return {
        "available": True, "url": url, "bytes": size,
        "sha256": sha256_file(dest), "final_url_host": response.url.split("/")[2],
    }



def apply_linked_mastoid_reference_to_all_channels(raw, tp9: str, tp10: str):
    """Apply the source PURSUE TP9/TP10 mean to EEG and EOG channels alike.

    The published project script subtracts the common mastoid reference from
    every recorded channel before forming bipolar HEOG/VEOG. MNE's default
    EEG-reference helper only changes EEG-typed channels, which would leave
    VEOG_L unreferenced while FP2 is referenced. Apply the same sample-wise
    reference to all recorded channels to preserve the source derivation.
    """
    if tp9 not in raw.ch_names or tp10 not in raw.ch_names:
        raise ValueError(f"Missing linked-mastoid channels {tp9}, {tp10}")
    reference = raw.get_data(picks=[tp9, tp10]).mean(axis=0)
    raw.apply_function(
        lambda channel_data: channel_data - reference,
        picks=raw.ch_names,
        channel_wise=True,
        n_jobs=1,
        verbose="ERROR",
    )
    return raw


def same_category_as_previous(values: pd.Series) -> pd.Series:
    """Return a 0/1 repetition flag; the first item has no predecessor."""
    return values.eq(values.shift(1)).fillna(False).astype(int)


def add_bipolar_eog_channel(raw, anode: str, cathode: str, channel_name: str):
    """Add an MNE bipolar channel with explicit EOG type and source polarity.

    MNE 1.13's set_bipolar_reference has no ch_type keyword. It inherits the
    anode's channel metadata, so explicitly set the derived channel to EOG
    afterwards. Preserve both source monopolar channels for auditability.
    """
    import mne

    raw = mne.set_bipolar_reference(
        raw,
        anode=anode,
        cathode=cathode,
        ch_name=channel_name,
        drop_refs=False,
        copy=False,
        verbose="ERROR",
    )
    raw.set_channel_types(
        {channel_name: "eog"},
        on_unit_change="ignore",
        verbose="ERROR",
    )
    if raw.get_channel_types(picks=[channel_name])[0] != "eog":
        raise RuntimeError(f"Derived channel {channel_name} was not typed as EOG")
    return raw


def classify_channels(raw, channels_tsv: Path) -> tuple[list[str], list[str], dict[str, str]]:
    channel_meta = pd.read_csv(channels_tsv, sep="\t", dtype=str).fillna("")
    label_col = "name" if "name" in channel_meta.columns else "label"
    labels = channel_meta[label_col].astype(str).tolist()

    # Match the raw EEGLAB header to the BIDS channel table after a small,
    # explicit alias normalization. PURSUE has one documented Mastoid L/R
    # naming variant; do not infer other channel identities.
    raw_by_canonical: dict[str, str] = {}
    for channel in raw.ch_names:
        key = canonical_channel(channel)
        if key in raw_by_canonical:
            raise ValueError(f"Duplicate raw channel identity after alias normalization: {key}")
        raw_by_canonical[key] = channel
    bids_to_raw: dict[str, str] = {}
    missing_bids = []
    for label in labels:
        key = canonical_channel(label)
        if key not in raw_by_canonical:
            missing_bids.append(label)
        else:
            bids_to_raw[label] = raw_by_canonical[key]
    if missing_bids:
        raise ValueError(f"BIDS channels absent from raw EEGLAB header: {missing_bids}")

    # Keep EEG and EOG roles from the BIDS names, not from guessed raw channel
    # types: the original .set commonly imports all channels as EEG.
    eog_labels = {
        label for label in labels
        if canonical_channel(label) in {"heogl", "heogr", "veogl"}
    }
    eeg_labels = [label for label in labels if label not in eog_labels]
    if len(eeg_labels) != 29 or len(eog_labels) != 3:
        raise ValueError(
            f"Expected 29 EEG and 3 EOG labels, found {len(eeg_labels)} and {len(eog_labels)}"
        )

    eeg = [bids_to_raw[label] for label in eeg_labels]
    eog = [bids_to_raw[label] for label in sorted(eog_labels)]
    eeg_by_canonical = {canonical_channel(label): bids_to_raw[label] for label in eeg_labels}
    scalp = []
    for name in SCALP:
        key = canonical_channel(name)
        if key not in eeg_by_canonical:
            # Preserve the cohort failure, but expose the source labels needed
            # to distinguish a true absent electrode from a naming mismatch.
            raise ValueError(
                f"Missing scalp channel {name}; "
                f"BIDS EEG labels={eeg_labels}; raw EEGLAB labels={raw.ch_names}"
            )
        scalp.append(eeg_by_canonical[key])

    eog_by_canonical = {canonical_channel(label): bids_to_raw[label] for label in eog_labels}
    for key in ["heogl", "heogr", "veogl"]:
        if key not in eog_by_canonical:
            raise ValueError(f"Missing EOG channel {key}")
    mapping = {
        "HEOG_L": eog_by_canonical["heogl"],
        "HEOG_R": eog_by_canonical["heogr"],
        "VEOG_L": eog_by_canonical["veogl"],
        "TP9": eeg_by_canonical["tp9"],
        "TP10": eeg_by_canonical["tp10"],
        "FP2": eeg_by_canonical["fp2"],
    }
    return scalp, eog, mapping


def build_sequence_predictors(formal_trials: pd.DataFrame, subject: str) -> pd.DataFrame:
    x_binary, x_categorical, _, _ = build_predictions(formal_trials)
    ordered = formal_trials.sort_values(
        ["candidate_block_index_from_digit1_runs", "candidate_task_trial_index"],
        kind="stable",
    ).reset_index(drop=True)
    if len(ordered) != x_binary.shape[0] * x_binary.shape[1]:
        raise ValueError(f"{subject}: predictor rows do not align with the 5 × 40 sequence")
    out = ordered.copy()
    binary = x_binary.reshape(-1, x_binary.shape[-1])
    categorical = x_categorical.reshape(-1, x_categorical.shape[-1])
    for j, name in enumerate(BINARY_NAMES):
        out[name] = binary[:, j]
    for j, name in enumerate(CATEGORICAL_NAMES):
        out[name] = categorical[:, j]
    return out


def process_recording(
    session: requests.Session,
    subject: str,
    store: dict[str, Any],
    temp_root: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    import mne

    source_path = str(store["path"])
    event_rel = source_path.replace("_eeg.set", "_events.tsv")
    channels_rel = source_path.replace("_eeg.set", "_channels.tsv")
    sidecar_rel = source_path.replace("_eeg.set", "_eeg.json")
    event_path = temp_root / Path(event_rel).name
    channels_path = temp_root / Path(channels_rel).name
    sidecar_path = temp_root / Path(sidecar_rel).name
    set_path = temp_root / Path(source_path).name

    download_info = {
        "events": download(session, event_rel, event_path),
        "channels": download(session, channels_rel, channels_path),
        "eeg_json": download(session, sidecar_rel, sidecar_path),
        "set": download(session, source_path, set_path),
    }
    # EEGLAB may store data in a companion .fdt. Fetch it only if present.
    fdt_rel = source_path[:-4] + ".fdt"
    fdt_path = temp_root / Path(fdt_rel).name
    download_info["fdt"] = download(session, fdt_rel, fdt_path, optional=True)

    audit, counts, sidecar, rows = summarize_events(event_path, "pursue")
    trials = pd.DataFrame(rows)
    if trials.empty:
        raise ValueError(f"{subject}: no stimulus trials reconstructed")
    formal = trials.loc[~trials["candidate_initial_segment_event"].astype(bool)].copy()
    block_counts = formal.groupby("candidate_block_index_from_digit1_runs").size()
    if len(formal) != 200 or len(block_counts) != 5 or not np.all(block_counts.to_numpy() == 40):
        raise ValueError(
            f"{subject}: formal sequence incomplete: n={len(formal)}, "
            f"block_counts={block_counts.to_dict()}"
        )
    formal = build_sequence_predictors(formal, subject)
    formal["subject"] = subject

    events_raw = pd.read_csv(event_path, sep="\t", dtype={"value": str})
    eeg_json = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sfreq = float(eeg_json.get("SamplingFrequency", 0))
    if sfreq != 500.0:
        raise ValueError(f"{subject}: source BIDS sampling rate is {sfreq}, expected 500 Hz")
    stimulus_events = events_raw[events_raw["value"].astype(str).str.fullmatch(r"\d{2}")].copy()
    samples = pd.to_numeric(stimulus_events["sample"], errors="coerce")
    onsets = pd.to_numeric(stimulus_events["onset"], errors="coerce")
    if samples.isna().any() or onsets.isna().any():
        raise ValueError(f"{subject}: non-numeric sample/onset in stimulus events")
    alignment = np.rint(onsets.to_numpy() * sfreq).astype(int) - samples.to_numpy(dtype=int)
    max_alignment_error = int(np.max(np.abs(alignment))) if len(alignment) else 999
    if max_alignment_error > 1:
        raise ValueError(f"{subject}: event onset/sample mismatch (max {max_alignment_error} samples)")

    boundary_samples = pd.to_numeric(
        events_raw.loc[events_raw["value"].astype(str).eq("boundary"), "sample"],
        errors="coerce",
    ).dropna().to_numpy(dtype=int)

    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    if abs(float(raw.info["sfreq"]) - sfreq) > 1e-6:
        raise ValueError(f"{subject}: raw sfreq {raw.info['sfreq']} != sidecar {sfreq}")
    if raw.n_times != 0 and samples.max() >= raw.n_times:
        raise ValueError(f"{subject}: event sample exceeds raw recording length")

    scalp, eog, mapping = classify_channels(raw, channels_path)
    channel_types = {ch: "eog" for ch in eog}
    raw.set_channel_types(channel_types, on_unit_change="ignore", verbose="ERROR")
    raw = apply_linked_mastoid_reference_to_all_channels(raw, mapping["TP9"], mapping["TP10"])
    raw = add_bipolar_eog_channel(
        raw, anode=mapping["HEOG_R"], cathode=mapping["HEOG_L"],
        channel_name="HEOG_bipolar",
    )
    raw = add_bipolar_eog_channel(
        raw, anode=mapping["VEOG_L"], cathode=mapping["FP2"],
        channel_name="VEOG_bipolar",
    )
    raw.filter(
        l_freq=0.1, h_freq=30.0, method="iir",
        iir_params={"order": 4, "ftype": "butter"},
        phase="zero", picks=["eeg", "eog"], n_jobs=1, verbose="ERROR",
    )

    formal = formal.sort_values(
        ["candidate_block_index_from_digit1_runs", "candidate_task_trial_index"],
        kind="stable",
    ).reset_index(drop=True)
    formal_samples = pd.to_numeric(formal["stimulus_sample"], errors="raise").to_numpy(dtype=int)
    if len(formal_samples) != 200 or len(np.unique(formal_samples)) != 200:
        raise ValueError(f"{subject}: duplicate or missing formal stimulus samples")
    code_values = pd.to_numeric(formal["raw_event_code"], errors="raise").to_numpy(dtype=int)
    if not set(code_values).issubset(TARGET_CODES):
        raise ValueError(f"{subject}: unexpected formal stimulus event codes")
    event_id = {f"stim_{code}": int(code) for code in sorted(np.unique(code_values))}
    mne_events = np.column_stack([formal_samples, np.zeros(len(formal_samples), int), code_values])

    formal["crosses_boundary"] = [
        bool(np.any((boundary_samples > sample - int(0.2 * sfreq)) &
                    (boundary_samples <= sample + int(0.8 * sfreq))))
        for sample in formal_samples
    ]
    metadata_cols = [
        "raw_stimulus_index", "candidate_task_trial_index",
        "candidate_block_index_from_digit1_runs", "stimulus_onset_s",
        "stimulus_sample", "raw_event_code", "code_digit_1", "code_digit_2",
        "designated_target_category_index", "physical_stimulus_category_index",
        "category_mapping_provenance", "diagonal_code_target_status",
        "matched_response_code_200_1000ms", "matched_response_latency_s",
        "crosses_boundary",
    ] + BINARY_NAMES + CATEGORICAL_NAMES
    metadata = formal[metadata_cols].copy()
    epochs = mne.Epochs(
        raw, mne_events, event_id=event_id, tmin=-0.2, tmax=0.8,
        baseline=(-0.2, 0.0), preload=True, reject_by_annotation=False,
        metadata=metadata, verbose="ERROR",
    )
    kept_indices = np.asarray(epochs.selection, dtype=int)
    kept = formal.iloc[kept_indices].copy().reset_index(drop=True)
    if not len(epochs):
        raise ValueError(f"{subject}: no complete stimulus-locked epochs")

    times = epochs.times
    eog_window = (times >= -0.15) & (times <= 0.15)
    p3_window = (times >= 0.3) & (times <= 0.6)
    p3_early_window = (times >= 0.25) & (times <= 0.5)
    if not eog_window.any() or not p3_window.any():
        raise ValueError("Epoch time grid does not contain requested windows")

    veog = epochs.get_data(picks=["VEOG_bipolar"], copy=False)[:, 0, :] * 1e6
    heog = epochs.get_data(picks=["HEOG_bipolar"], copy=False)[:, 0, :] * 1e6
    kept["max_abs_VEOG_150ms_uV"] = np.max(np.abs(veog[:, eog_window]), axis=1)
    kept["max_abs_HEOG_150ms_uV"] = np.max(np.abs(heog[:, eog_window]), axis=1)
    kept["ocular_threshold_rejected"] = kept["max_abs_VEOG_150ms_uV"] > 100.0
    kept["correct_response"] = kept["matched_response_code_200_1000ms"].astype(str).eq("201")
    kept["incorrect_response"] = kept["matched_response_code_200_1000ms"].astype(str).eq("202")
    kept["included_primary"] = (
        kept["correct_response"]
        & ~kept["ocular_threshold_rejected"]
        & ~kept["crosses_boundary"]
    )

    scalp_data = epochs.get_data(picks=scalp, copy=False) * 1e6
    sensor_means = scalp_data[:, :, p3_window].mean(axis=2)
    sensor_means_early = scalp_data[:, :, p3_early_window].mean(axis=2)
    for j, channel in enumerate(scalp):
        kept[f"{channel.upper()}_300_600_uV"] = sensor_means[:, j]
        kept[f"{channel.upper()}_250_500_uV"] = sensor_means_early[:, j]
    scalp_by_norm = {norm(ch): j for j, ch in enumerate(scalp)}
    cz = sensor_means[:, scalp_by_norm["cz"]]
    pz = sensor_means[:, scalp_by_norm["pz"]]
    kept["Cz_300_600_uV"] = cz
    kept["Pz_300_600_uV"] = pz
    kept["CzPz_mean_300_600_uV"] = (cz + pz) / 2.0
    kept["CzPz_mean_250_500_uV"] = (
        sensor_means_early[:, scalp_by_norm["cz"]] +
        sensor_means_early[:, scalp_by_norm["pz"]]
    ) / 2.0
    kept["rt_s"] = pd.to_numeric(kept["matched_response_latency_s"], errors="coerce")
    kept["target_status"] = kept["diagonal_code_target_status"]
    kept["physical_category_index"] = pd.to_numeric(
        kept["physical_stimulus_category_index"], errors="coerce"
    ).astype("Int64")
    kept["target_category_index"] = pd.to_numeric(
        kept["designated_target_category_index"], errors="coerce"
    ).astype("Int64")
    kept["same_category_as_previous"] = (
        kept.groupby("candidate_block_index_from_digit1_runs")["physical_category_index"]
        .transform(same_category_as_previous)
    )
    kept.loc[kept.groupby("candidate_block_index_from_digit1_runs").head(1).index,
             "same_category_as_previous"] = 0
    kept["epoch_retained"] = True

    # Restore omitted boundary/edge epochs in the final 200-row subject table.
    result = formal.merge(
        kept.drop(columns=[c for c in formal.columns if c in kept.columns and c not in metadata_cols],
                  errors="ignore"),
        on=["raw_stimulus_index", "stimulus_sample"], how="left", validate="one_to_one",
        suffixes=("", "_epoch"),
    )
    result["epoch_retained"] = result["epoch_retained"].fillna(False).astype(bool)
    result["ocular_threshold_rejected"] = result["ocular_threshold_rejected"].fillna(False).astype(bool)
    result["crosses_boundary"] = result["crosses_boundary"].fillna(False).astype(bool)
    result["correct_response"] = result["matched_response_code_200_1000ms"].astype(str).eq("201")
    result["included_primary"] = result["included_primary"].fillna(False).astype(bool)
    result["subject"] = subject
    # Restore stimulus-history and response fields for every formal row,
    # including epochs omitted at recording edges or by boundary handling.
    result["target_status"] = result["diagonal_code_target_status"]
    result["physical_category_index"] = pd.to_numeric(
        result["physical_stimulus_category_index"], errors="coerce"
    ).astype("Int64")
    result["target_category_index"] = pd.to_numeric(
        result["designated_target_category_index"], errors="coerce"
    ).astype("Int64")
    result["rt_s"] = pd.to_numeric(result["matched_response_latency_s"], errors="coerce")
    result["same_category_as_previous"] = (
        result.groupby("candidate_block_index_from_digit1_runs")["physical_category_index"]
        .transform(same_category_as_previous)
    )
    result.loc[result.groupby("candidate_block_index_from_digit1_runs").head(1).index,
               "same_category_as_previous"] = 0

    summary = {
        "subject": subject,
        "source_path": source_path,
        "source_sha256": download_info["set"]["sha256"],
        "source_bytes": download_info["set"]["bytes"],
        "sfreq_hz": float(raw.info["sfreq"]),
        "n_channels_raw": len(raw.ch_names),
        "n_eeg_channels": len([ch for ch in raw.ch_names if raw.get_channel_types(picks=[ch])[0] == "eeg"]),
        "n_eog_channels": len([ch for ch in raw.ch_names if raw.get_channel_types(picks=[ch])[0] == "eog"]),
        "reference": "TP9/TP10 arithmetic mean applied to all EEG and EOG channels (offline)",
        "bipolar_HEOG": "HEOG_R minus HEOG_L, matching source channel order 30 minus 31",
        "bipolar_VEOG": "VEOG_L minus FP2, matching source channel order 32 minus 17",
        "filter": "4th-order Butterworth IIR, zero-phase, 0.1-30 Hz",
        "epoch": "−200 to +800 ms; baseline −200 to 0 ms",
        "ocular_rule": "max absolute bipolar VEOG in −150 to +150 ms >100 µV",
        "n_formal_trials": int(len(result)),
        "n_epoch_retained": int(result["epoch_retained"].sum()),
        "n_correct_response": int(result["correct_response"].sum()),
        "n_veog_rejected": int(result["ocular_threshold_rejected"].sum()),
        "n_boundary_crossing": int(result["crosses_boundary"].sum()),
        "n_primary_included": int(result["included_primary"].sum()),
        "target_accuracy": float(
            result.loc[result["target_status"].eq("rare_target"), "correct_response"].mean()
        ),
        "nontarget_accuracy": float(
            result.loc[result["target_status"].eq("frequent_nontarget"), "correct_response"].mean()
        ),
        "below_78pct_both_conditions_source_benchmark": bool(
            result.loc[result["target_status"].eq("rare_target"), "correct_response"].mean() < 0.78
            and result.loc[result["target_status"].eq("frequent_nontarget"), "correct_response"].mean() < 0.78
        ),
        "manual_ica_review": "not performed; this is pre-ICA unreviewed development output",
        "all_store_physical_metadata_gate": "passed in PURSUE NEMAR audit run #10; see docs/pursue_signal_metadata_audit.md",
        "max_onset_sample_mismatch_samples": max_alignment_error,
        "n_event_codes": int(len(counts)),
        "raw_unit": "NEMAR all-store metadata uV; sampled raw .set scale verified against NEMAR physical signal",
    }
    del raw, epochs, scalp_data, sensor_means, sensor_means_early
    return result, summary, {
        "download": download_info,
        "event_audit": audit,
        "event_counts": counts,
        "eeg_sidecar": eeg_json,
        "channels": pd.read_csv(channels_path, sep="\t").to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-subjects", type=int, default=0,
                        help="0 processes every complete sequence; positive values are smoke-test limits")
    parser.add_argument("--sleep-seconds", type=float, default=0.1)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "CogSci2027-PURSUE-EEG-Validation/1.0"})
    index_response = session.get(INDEX_URL, timeout=(20, 120))
    index_response.raise_for_status()
    index = index_response.json()
    if index.get("source_commit") != SOURCE_COMMIT:
        raise ValueError(f"PURSUE source commit changed: {index.get('source_commit')}")
    stores = sorted(index.get("stores", []), key=lambda s: str(s.get("path", "")))
    if len(stores) != 286:
        raise ValueError(f"Expected 286 indexed stores, found {len(stores)}")

    all_trials, qc_rows, exclusion_rows, errors = [], [], [], []
    provenance_rows = []
    complete_count = 0
    processing_attempt_count = 0
    for i, store in enumerate(stores, 1):
        subject = str(store["path"]).split("/")[0]
        print(f"[{i}/{len(stores)}] sequence/event audit {subject}", flush=True)
        try:
            event_rel = str(store["path"]).replace("_eeg.set", "_events.tsv")
            with tempfile.TemporaryDirectory(prefix=f"pursue_{subject}_") as temp_dir:
                temp_root = Path(temp_dir)
                event_path = temp_root / Path(event_rel).name
                event_info = download(session, event_rel, event_path)
                audit, counts, sidecar, rows = summarize_events(event_path, "pursue")
                trials = pd.DataFrame(rows)
                formal = trials.loc[~trials["candidate_initial_segment_event"].astype(bool)]
                block_counts = formal.groupby("candidate_block_index_from_digit1_runs").size()
                complete = (
                    len(formal) == 200 and len(block_counts) == 5
                    and np.all(block_counts.to_numpy() == 40)
                )
                provenance_rows.append({
                    "subject": subject, "event_path": event_rel,
                    "event_bytes": event_info["bytes"], "event_sha256": event_info["sha256"],
                    "n_formal_trials": len(formal),
                    "block_counts": json.dumps({str(k): int(v) for k,v in block_counts.items()}),
                    "complete_5x40": bool(complete),
                    "n_codes": len(counts),
                })
                if not complete:
                    exclusion_rows.append({
                        "subject": subject, "reason": "incomplete_formal_5x40_sequence",
                        "n_formal_trials": len(formal),
                        "block_counts": json.dumps({str(k): int(v) for k,v in block_counts.items()}),
                        "event_path": event_rel,
                    })
                    continue
                complete_count += 1
                if args.max_subjects and processing_attempt_count >= args.max_subjects:
                    continue
                processing_attempt_count += 1
                # Reuse the already downloaded event TSV by copying it into the
                # processing temp directory expected by process_recording.
                process_temp = temp_root / "process"
                process_temp.mkdir()
                (process_temp / event_path.name).write_bytes(event_path.read_bytes())
                # process_recording re-fetches event/channel/sidecar/source files;
                # all writes are temporary and removed after this participant.
                trial_table, qc, extra = process_recording(
                    session, subject, store, process_temp, args.output_dir
                )
                all_trials.append(trial_table)
                qc_rows.append(qc)
                (args.output_dir / f"{subject}_source_manifest.json").write_text(
                    json.dumps({
                        "subject": subject, "source_commit": SOURCE_COMMIT,
                        "source_path": store["path"], "details": extra,
                    }, indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"  processed {qc['n_primary_included']}/200 primary trials "
                    f"(VEOG rejected {qc['n_veog_rejected']})",
                    flush=True,
                )
                time.sleep(args.sleep_seconds)
        except Exception as exc:
            errors.append({
                "subject": subject, "path": str(store.get("path", "")),
                "error": f"{type(exc).__name__}: {exc}",
            })
            print(f"  ERROR {subject}: {type(exc).__name__}: {exc}", flush=True)

    pd.DataFrame(provenance_rows).to_csv(args.output_dir / "pursue_event_manifest.tsv", sep="\t", index=False)
    pd.DataFrame(exclusion_rows).to_csv(args.output_dir / "pursue_sequence_exclusions.tsv", sep="\t", index=False)
    pd.DataFrame(qc_rows).to_csv(args.output_dir / "pursue_participant_qc.tsv", sep="\t", index=False)
    trial_table = pd.concat(all_trials, ignore_index=True) if all_trials else pd.DataFrame()
    if not trial_table.empty:
        trial_table.to_csv(
            args.output_dir / "pursue_trial_level_eeg.tsv.gz",
            sep="\t", index=False, compression="gzip",
        )
        retention = (
            trial_table.groupby(["subject", "target_status"], dropna=False)
            .agg(
                n_formal_trials=("raw_stimulus_index", "size"),
                n_epoch_retained=("epoch_retained", "sum"),
                n_veog_assessed=("max_abs_VEOG_150ms_uV", "count"),
                n_veog_rejected=("ocular_threshold_rejected", "sum"),
                n_correct_response=("correct_response", "sum"),
                n_boundary_crossing=("crosses_boundary", "sum"),
                n_primary_included=("included_primary", "sum"),
            )
            .reset_index()
        )
        for numerator, denominator, output in [
            ("n_epoch_retained", "n_formal_trials", "epoch_retention_rate"),
            ("n_correct_response", "n_formal_trials", "correct_response_rate"),
            ("n_veog_rejected", "n_veog_assessed", "veog_rejection_rate_among_assessed"),
            ("n_primary_included", "n_formal_trials", "primary_retention_rate"),
        ]:
            retention[output] = (
                retention[numerator] / retention[denominator].replace(0, np.nan)
            )
        retention["bad_channel_review_status"] = "pending blinded ICA review; no channels auto-excluded"
        retention.to_csv(
            args.output_dir / "pursue_retention_by_condition.tsv",
            sep="\t", index=False,
        )
    report = {
        "dataset_id": "on007056",
        "source_commit": SOURCE_COMMIT,
        "index_store_count": len(stores),
        "complete_sequence_count": complete_count,
        "processed_count": len(qc_rows),
        "sequence_incomplete_count": len(exclusion_rows),
        "processing_error_count": len(errors),
        "errors": errors,
        "analysis_parameters": {
            "source_sampling_rate_hz": 500,
            "source_reference": "common",
            "analysis_reference": "sample-wise TP9/TP10 average subtracted from all EEG and EOG channels, from public PURSUEmastoidref.txt",
            "bipolar_HEOG": "HEOG_R minus HEOG_L (source channels 30 minus 31)",
            "bipolar_VEOG": "VEOG_L minus FP2 (source channels 32 minus 17)",
            "filter": "4th-order Butterworth IIR zero-phase 0.1–30 Hz",
            "epoch": "−200 to +800 ms",
            "baseline": "−200 to 0 ms",
            "ocular_threshold": "max absolute bipolar VEOG in −150 to +150 ms >100 µV",
            "primary_trial_rule": "formal 5×40 stimulus; correct response 201; VEOG threshold pass; epoch does not cross a boundary",
            "P3": "300–600 ms sensor mean amplitude; Cz, Pz and Cz/Pz ROI; 27 common scalp sensors",
            "no_ica_exclusion": True,
            "published_78pct_both_conditions_rule": "reported as a source benchmark only; not applied as a primary archive-wide exclusion because the published 140-person subset is not mapped to the 286-recording release",
            "no_pursue_parameter_tuning": True,
        },
        "manual_ica_review": "not performed; these are pre-ICA unreviewed EEG outcomes",
        "condition_specific_retention": "pursue_retention_by_condition.tsv reports epoch, EOG, response, boundary, and primary retention separately by subject and rare/frequent target status",
        "bad_channel_review": "pending blinded ICA review; no channel auto-exclusions",
        "confirmatory_status": "not confirmatory until blinded ICA review and frozen ERP CORE transfer validation are complete",
        "code_commit": __import__("os").environ.get("GITHUB_SHA", "local"),
    }
    (args.output_dir / "pursue_preprocessing_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({k:v for k,v in report.items() if k != "errors"}, indent=2), flush=True)
    if errors:
        raise SystemExit(f"{len(errors)} PURSUE records failed processing; see report and per-subject manifests")
    if args.max_subjects == 0 and len(qc_rows) != complete_count:
        raise SystemExit(f"Processed {len(qc_rows)} of {complete_count} complete event sequences")


if __name__ == "__main__":
    main()
