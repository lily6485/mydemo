#!/usr/bin/env python3
"""Extract block-wise theta wPLI networks and split-level prediction rows.

This is an expensive local-data step. It expects a complete OpenNeuro BIDS
snapshot and an already frozen common-channel template. It deliberately stops
when selected item epochs are not balanced after annotation rejection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from cogsci_network_stability.behavior import read_behavior_tsv, reconcile_behavior, split_behavioral_outcome
from cogsci_network_stability.connectivity import block_stability, debiased_wpli2
from cogsci_network_stability.eeg import load_raw_eeg, make_epochs, select_balanced_item_events
from cogsci_network_stability.events import complete_block_summary, item_metadata, trial_table
from cogsci_network_stability.preprocessing import apply_average_reference, apply_source_paper_csd
from cogsci_network_stability.splits import block_splits, validate_block_design


def one_file(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one {pattern} in {folder}, found {len(hits)}")
    return hits[0]


def theta_power_db(data: np.ndarray, sfreq: float, fmin: float, fmax: float) -> float:
    """Mean channel/epoch theta power in dB of squared CSD units, using Welch PSD."""
    if data.ndim != 3:
        raise ValueError("Expected epochs x channels x time array")
    nperseg = min(1024, data.shape[-1])
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    band = (freqs >= fmin) & (freqs <= fmax)
    if band.sum() < 2:
        raise ValueError("Insufficient frequency bins in theta band")
    power = trapezoid(psd[..., band], x=freqs[band], axis=-1)
    return float(10.0 * np.log10(max(float(np.nanmean(power)), np.finfo(float).tiny)))


def summarize_available_epoch_counts(
    retained_indices: dict[tuple[int, str], np.ndarray],
    source_blocks: list[int] | tuple[int, ...],
) -> dict[str, int]:
    """Summarize annotation-retained epochs before equal-count network subsampling.

    Counts are taken from the already balanced selected-item set, after MNE
    annotation rejection but before drawing the fixed minimum number used for
    each block-condition network. The pooled total is the model's valid-epoch
    QC covariate; condition-specific counts are retained for audit.
    """
    blocks = [int(x) for x in source_blocks]
    if not blocks or len(blocks) != len(set(blocks)):
        raise ValueError("source_blocks must be non-empty and unique")
    required = {
        (block, condition)
        for block in blocks
        for condition in ("memory", "control")
    }
    missing = required.difference(retained_indices)
    if missing:
        raise ValueError(f"Missing retained-epoch counts for {sorted(missing)}")
    memory = sum(len(retained_indices[(block, "memory")]) for block in blocks)
    passive = sum(len(retained_indices[(block, "control")]) for block in blocks)
    return {
        "memory_available_epoch_count": int(memory),
        "passive_available_epoch_count": int(passive),
        "valid_epoch_count": int(memory + passive),
    }


def load_common_channels(path: Path) -> list[str]:
    channels = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    channels = [name for name in channels if name and not name.startswith("#")]
    if len(channels) < 8 or len(channels) != len(set(channels)):
        raise ValueError("Common-channel template must contain >=8 unique channel names")
    return channels


def process_subject(
    bids_root: Path,
    participant_id: str,
    common_channels: list[str],
    output_dir: Path,
    seed: int,
    min_common_epochs: int,
    theta_band: tuple[float, float],
    bandpass: tuple[float, float],
    *,
    prepared_raw=None,
    events_table: pd.DataFrame | None = None,
    behavior_table: pd.DataFrame | None = None,
    prepared_raw_filtered: bool = False,
    prepared_epochs=None,
    prepared_sfreq: float | None = None,
    bad_channel_count: int | None = None,
    resting_signal_quality: float | None = None,
) -> list[dict[str, object]]:
    subject_dir = bids_root / participant_id
    eeg_dir, beh_dir = subject_dir / "eeg", subject_dir / "beh"
    events_path = one_file(eeg_dir, "*_task-memory_events.tsv")
    behavior_path = one_file(beh_dir, "*_task-memory_beh.tsv")
    set_path = one_file(eeg_dir, "*_task-memory_eeg.set")

    events = events_table.copy() if events_table is not None else pd.read_csv(events_path, sep="\t")
    behavior = behavior_table.copy() if behavior_table is not None else read_behavior_tsv(behavior_path)
    all_item_rows = item_metadata(events, participant_id)
    all_trials = trial_table(all_item_rows)
    block_summary = complete_block_summary(all_trials)
    n_blocks = int(block_summary["n_complete_blocks"])
    if n_blocks not in (8, 9):
        raise ValueError(f"{participant_id}: expected 8 or 9 complete blocks, found {n_blocks}")
    # Discard only the incomplete trailing block, if present. It is not a
    # complete analysis unit and must not shift the nine planned blocks.
    item_rows = all_item_rows.loc[all_item_rows.block <= n_blocks].copy()
    trials = trial_table(item_rows)
    design_qc = validate_block_design(trials)
    if not design_qc["valid"]:
        raise ValueError(f"{participant_id}: block-design QC failed: {design_qc['errors']}")

    excluded_tail_behavior_rows = 0
    if "trial" in behavior.columns:
        behavior_trial = pd.to_numeric(behavior["trial"], errors="coerce")
        tail_mask = behavior_trial > n_blocks * 18
        excluded_tail_behavior_rows = int(tail_mask.sum())
        behavior = behavior.loc[~tail_mask].copy()

    merged, behavior_qc = reconcile_behavior(item_rows, behavior)
    behavior_qc["excluded_partial_tail_behavior_rows"] = excluded_tail_behavior_rows
    if behavior_qc["unmatched_behavior_or_event_trials"]:
        raise ValueError(f"{participant_id}: event/behavior mismatch: {behavior_qc}")
    if behavior_qc["score_trigger_mismatches"] or behavior_qc["event_trigger_mask_mismatches"]:
        raise ValueError(f"{participant_id}: behavior score mismatch: {behavior_qc}")

    # Select exactly the same named positions, list-length counts, and trial counts in every block.
    selected = select_balanced_item_events(
        events,
        participant_id,
        blocks=list(range(1, n_blocks + 1)),
        seed=seed,
        common_positions=(1, 2, 3, 4, 5),
        trials_per_length=2,
    )

    # Preprocessing can be shared across all fold templates for one
    # participant: filter/reference/CSD are applied to the complete EEG
    # montage, then each fold picks its own frozen channel subset. The
    # participant-major DataLad runner prepares these epochs once to avoid
    # loading/filtering the multi-GB continuous recording five times.
    if prepared_epochs is not None:
        if prepared_sfreq is None or not np.isfinite(prepared_sfreq):
            raise ValueError("prepared_sfreq is required with prepared_epochs")
        epochs = prepared_epochs.copy()
        epochs.pick(common_channels)
        epochs.reorder_channels(common_channels)
        sfreq = float(prepared_sfreq)
        raw = None
    else:
        raw = (
            prepared_raw.copy()
            if prepared_raw is not None
            else load_raw_eeg(set_path, l_freq=bandpass[0], h_freq=bandpass[1])
        )
        if not np.isclose(raw.info["sfreq"], 1000.0):
            raise ValueError(f"{participant_id}: expected 1000 Hz, found {raw.info['sfreq']}")
        missing_channels = sorted(set(common_channels).difference(raw.ch_names))
        if missing_channels:
            raise ValueError(f"{participant_id}: common template channels missing: {missing_channels}")
        # Apply reference and CSD on the complete EEG montage. Only after
        # spatial preprocessing do we select fold-frozen common channels.
        raw.pick("eeg")
        if not raw.preload:
            raw.load_data()
        if prepared_raw is not None and not prepared_raw_filtered:
            raw.filter(
                l_freq=bandpass[0], h_freq=bandpass[1], picks="eeg", verbose="ERROR"
            )
        apply_average_reference(raw)
        epochs = make_epochs(raw, selected, tmin=0.1, tmax=1.9)
        epochs = apply_source_paper_csd(epochs)
        epochs.pick(common_channels)
        epochs.reorder_channels(common_channels)
        sfreq = float(raw.info["sfreq"])

    if epochs.metadata is None:
        raise RuntimeError(f"{participant_id}: MNE epoch metadata unavailable")
    metadata = epochs.metadata.reset_index(drop=True)
    if len(metadata) != len(epochs):
        raise RuntimeError(f"{participant_id}: MNE epoch metadata misaligned")

    # Record retained epochs in every block x condition cell. Equalize to the
    # participant-specific minimum; freeze this threshold before confirmation.
    retained_indices: dict[tuple[int, str], np.ndarray] = {}
    for block in range(1, n_blocks + 1):
        for condition in ("memory", "control"):
            mask = (metadata["block"] == block) & (metadata["condition"] == condition)
            retained_indices[(block, condition)] = np.flatnonzero(mask.to_numpy())
    available_epoch_counts = {
        key: len(indices) for key, indices in retained_indices.items()
    }
    min_retained = min(available_epoch_counts.values())
    if min_retained < min_common_epochs:
        counts = {f"{b}_{c}": len(ix) for (b, c), ix in retained_indices.items()}
        raise ValueError(
            f"{participant_id}: minimum retained epochs per block-condition is {min_retained}, "
            f"below frozen threshold {min_common_epochs}; counts={counts}"
        )

    matrices: dict[str, list[np.ndarray]] = {"memory": [], "control": []}
    epoch_counts: dict[tuple[int, str], int] = {}
    power_db: dict[tuple[int, str], float] = {}
    for block in range(1, n_blocks + 1):
        for condition in ("memory", "control"):
            indices = retained_indices[(block, condition)]
            token = f"{seed}|{participant_id}|{block}|{condition}|{min_common_epochs}".encode("utf-8")
            stable_seed = int.from_bytes(hashlib.sha256(token).digest()[:4], "little")
            rng = np.random.default_rng(stable_seed)
            chosen = np.sort(rng.choice(indices, size=min_common_epochs, replace=False))
            block_epochs = epochs[chosen]
            data = block_epochs.get_data()
            matrices[condition].append(
                debiased_wpli2(data, sfreq, fmin=theta_band[0], fmax=theta_band[1])
            )
            epoch_counts[(block, condition)] = len(block_epochs)
            power_db[(block, condition)] = theta_power_db(
                data, sfreq, theta_band[0], theta_band[1]
            )

    blocks = np.arange(1, n_blocks + 1)
    memory_array = np.stack(matrices["memory"])
    control_array = np.stack(matrices["control"])
    output_dir.mkdir(parents=True, exist_ok=True)
    subject_npz = output_dir / f"{participant_id}_block_networks.npz"
    np.savez_compressed(
        subject_npz,
        blocks=blocks,
        channels=np.asarray(common_channels, dtype=str),
        memory_wpli2=memory_array,
        control_wpli2=control_array,
        split_schemes=np.asarray(list(block_splits(n_blocks)), dtype=str),
    )

    rows: list[dict[str, object]] = []
    schemes = block_splits(n_blocks)
    for scheme, (half_a, half_b) in schemes.items():
        stability = {
            "memory": {
                "A": block_stability([memory_array[b - 1] for b in half_a]),
                "B": block_stability([memory_array[b - 1] for b in half_b]),
            },
            "control": {
                "A": block_stability([control_array[b - 1] for b in half_a]),
                "B": block_stability([control_array[b - 1] for b in half_b]),
            },
        }
        outcomes = {
            "A": split_behavioral_outcome(merged, half_a),
            "B": split_behavioral_outcome(merged, half_b),
        }
        for source_half, target_half, source_blocks in (
            ("A", "B", half_a),
            ("B", "A", half_b),
        ):
            available_counts = summarize_available_epoch_counts(
                retained_indices, source_blocks
            )
            memory_epochs_used = sum(epoch_counts[(b, "memory")] for b in source_blocks)
            passive_epochs_used = sum(epoch_counts[(b, "control")] for b in source_blocks)
            mean_theta_power = float(np.mean([power_db[(b, "memory")] for b in source_blocks]))
            rows.append(
                {
                    "participant_id": participant_id,
                    "n_blocks": n_blocks,
                    "split_scheme": scheme,
                    "source_half": source_half,
                    "target_half": target_half,
                    "memory_network_stability_fisher_z": stability["memory"][source_half]["median_fisher_z"],
                    "passive_network_stability_fisher_z": stability["control"][source_half]["median_fisher_z"],
                    "theta_power_db": mean_theta_power,
                    **available_counts,
                    "network_epochs_used_memory": int(memory_epochs_used),
                    "network_epochs_used_passive": int(passive_epochs_used),
                    "partial_tail_trial_count": block_summary["partial_tail_trial_count"],
                    "partial_tail_memory_trials": block_summary["partial_tail_memory_trials"],
                    "partial_tail_control_trials": block_summary["partial_tail_control_trials"],
                    "minimum_available_epochs_per_block_condition": min_retained,
                    "balanced_epochs_per_block_condition": min_common_epochs,
                    "target_recall_rate": outcomes[target_half],
                    "bad_channel_count": (
                        int(bad_channel_count) if bad_channel_count is not None else np.nan
                    ),
                    "resting_signal_quality": (
                        float(resting_signal_quality)
                        if resting_signal_quality is not None else np.nan
                    ),
                    "missing_verbatim_responses_source": behavior_qc["missing_verbatim_responses"],
                    "subject_network_file": subject_npz.name,
                    "status": "exploratory_partial_source_preprocessing",
                    "spatial_template_scope": "global_metadata_intersection_all_eligible_development_only",
                }
            )
    if raw is not None:
        raw.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--channel-template", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--participant-ids", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument("--min-common-epochs", type=int, required=True, help="Predefined minimum retained epoch count shared across all blocks and conditions within a subject")
    parser.add_argument("--l-freq", type=float, default=1.0)
    parser.add_argument("--h-freq", type=float, default=45.0)
    parser.add_argument(
        "--allow-raw-provisional", action="store_true",
        help="Allow exploratory connectivity on filtered raw data without AMICA/CSD/manual artifact replication. Never use as confirmatory results.",
    )
    parser.add_argument("--theta-low", type=float, default=4.0)
    parser.add_argument("--theta-high", type=float, default=7.0)
    parser.add_argument("--include-eight-block", action="store_true")
    args = parser.parse_args()

    if not args.allow_raw_provisional:
        parser.error(
            "Confirmatory extraction is blocked: the published AMICA/average-reference/CSD/manual-artifact pipeline "
            "has not been reproduced. Use --allow-raw-provisional only for explicitly exploratory checks. "
            "See docs/PREPROCESSING_REPLICATION.md."
        )

    participants = pd.read_csv(args.bids_root / "participants.tsv", sep="\t", dtype=str)
    candidates = participants.loc[participants["EEG_excluded"].str.lower() != "yes", "participant_id"].tolist()
    if args.participant_ids:
        unknown = set(args.participant_ids).difference(candidates)
        if unknown:
            raise ValueError(f"Requested participants are not EEG-eligible: {sorted(unknown)}")
        candidates = args.participant_ids

    common_channels = load_common_channels(args.channel_template)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for participant_id in candidates:
        try:
            rows = process_subject(
                args.bids_root,
                participant_id,
                common_channels,
                args.out_dir / "block_networks",
                args.seed,
                args.min_common_epochs,
                (args.theta_low, args.theta_high),
                (args.l_freq, args.h_freq),
            )
            if rows[0]["n_blocks"] == 8 and not args.include_eight_block:
                failures.append(
                    {"participant_id": participant_id, "reason": "eight_block_sensitivity_only; pass --include-eight-block"}
                )
                continue
            all_rows.extend(rows)
        except Exception as exc:  # noqa: BLE001 - record subject failures and continue auditably
            failures.append({"participant_id": participant_id, "reason": f"{type(exc).__name__}: {exc}"})

    pd.DataFrame(all_rows).to_csv(args.out_dir / "split_level_features.csv", index=False)
    pd.DataFrame(failures).to_csv(args.out_dir / "extraction_failures.csv", index=False)
    summary = {
        "n_candidates": len(candidates),
        "n_subjects_with_features": len({r["participant_id"] for r in all_rows}),
        "n_split_direction_rows": len(all_rows),
        "n_failures_or_deferred": len(failures),
        "confirmatory_model_ready": False,
        "preprocessing_status": "raw 1-45 Hz filter only; AMICA, average reference, manual artifact rejection, and CSD not reproduced",
        "min_common_epochs_per_block_condition": args.min_common_epochs,
        "reason_model_not_ready": "outputs are exploratory only; original preprocessing replication, outer-training-fold spatial templates, and QC covariates are incomplete",
        "spatial_template_scope": "global_metadata_intersection_all_eligible_development_only",
    }
    (args.out_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
