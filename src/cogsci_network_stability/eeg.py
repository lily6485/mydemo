"""EEGLAB reading and matched block-level epoch extraction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .events import item_metadata


def load_raw_eeg(set_file: str | Path, l_freq: float = 1.0, h_freq: float = 45.0):
    """Load one EEGLAB file and apply the source-paper 1-45 Hz band-pass.

    This helper does not perform AMICA, average reference, manual artifact
    rejection, or CSD; those steps must be completed and logged separately
    before confirmatory analysis.
    """
    import mne

    raw = mne.io.read_raw_eeglab(str(set_file), preload=True, verbose="ERROR")
    raw.filter(l_freq=l_freq, h_freq=h_freq, picks="eeg", verbose="ERROR")
    return raw


def _stable_seed(seed: int, participant_id: str, block: int, length: int) -> int:
    token = f"{seed}|{participant_id}|{block}|{length}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:4], "little")


def select_balanced_item_events(
    events: pd.DataFrame,
    participant_id: str,
    blocks: list[int],
    seed: int = 20271223,
    common_positions: tuple[int, ...] = (1, 2, 3, 4, 5),
    trials_per_length: int = 2,
) -> pd.DataFrame:
    """Select equal per-block trial counts and the same ordinal item positions.

    ds003838 has four memory trials and two passive trials per list length in a
    complete block. The primary balanced estimate samples two memory trials
    without replacement and uses both passive trials. Sampling is deterministic.
    """
    items = item_metadata(events, participant_id)
    chosen: list[pd.DataFrame] = []
    for block in blocks:
        for condition in ("memory", "control"):
            for length in (5, 9, 13):
                subset = items.loc[
                    (items.block == block)
                    & (items.condition == condition)
                    & (items.sequence_length == length)
                ]
                trial_ids = sorted(subset.trial_number.unique().tolist())
                expected = 4 if condition == "memory" else 2
                if len(trial_ids) != expected:
                    raise ValueError(
                        f"{participant_id} block {block} {condition} length {length}: "
                        f"expected {expected} trials, found {len(trial_ids)}"
                    )
                if condition == "memory":
                    rng = np.random.default_rng(_stable_seed(seed, participant_id, block, length))
                    trial_ids = sorted(rng.choice(trial_ids, size=trials_per_length, replace=False).tolist())
                use = subset.loc[
                    subset.trial_number.isin(trial_ids)
                    & subset.position.isin(common_positions)
                ].copy()
                chosen.append(use)
    if not chosen:
        raise ValueError("No task items selected")
    result = pd.concat(chosen, ignore_index=True)
    return result.sort_values(["block", "condition", "sequence_length", "trial_number", "position"])


def make_epochs(raw, selected_items: pd.DataFrame, tmin: float = 0.1, tmax: float = 1.9):
    """Epoch the raw recording on BIDS sample indices with item metadata attached."""
    import mne

    # Selection is intentionally grouped by block/condition/length, not by
    # recording time. MNE requires monotonically ordered event samples, so
    # sort once and keep metadata in the exact same order.
    selected_items = selected_items.sort_values("sample").reset_index(drop=True)
    source_samples = pd.to_numeric(
        selected_items["sample"], errors="raise"
    ).to_numpy(dtype=float)
    if not np.isfinite(source_samples).all():
        raise ValueError("One or more event sample values are non-finite")
    # BIDS ds003838 contains one half-sample event time (sub-042). MNE event
    # arrays require integer samples, so use deterministic nearest-sample
    # rounding rather than truncating toward zero.
    samples = np.rint(source_samples).astype(int)
    selected_items = selected_items.copy()
    selected_items["source_sample_float"] = source_samples
    selected_items["sample_index_used"] = samples
    selected_items["sample_rounding_offset_samples"] = samples - source_samples
    if np.any(samples < raw.first_samp) or np.any(samples >= raw.first_samp + raw.n_times):
        raise ValueError("One or more rounded event samples fall outside the raw recording")
    event_array = np.column_stack(
        [samples, np.zeros(len(samples), dtype=int), np.ones(len(samples), dtype=int)]
    )
    metadata = selected_items[
        ["participant_id", "trial_number", "block", "condition", "sequence_length", "position",
         "source_sample_float", "sample_index_used", "sample_rounding_offset_samples"]
    ].reset_index(drop=True)
    epochs = mne.Epochs(
        raw,
        event_array,
        event_id={"digit": 1},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        reject_by_annotation=True,
        metadata=metadata,
        verbose="ERROR",
    )
    return epochs


def make_blockwise_preprocessed_epochs(
    raw,
    events: pd.DataFrame,
    participant_id: str,
    *,
    seed: int = 20271223,
    blocks: list[int] | None = None,
    padding_seconds: float = 10.0,
    source_epoch: tuple[float, float] = (-1.5, 3.5),
    analysis_window: tuple[float, float] = (0.1, 1.9),
) -> tuple[object, dict[int, dict[str, int | float]]]:
    """Filter/reference/CSD one padded task block at a time on the full EEG montage.

    The EEGLAB Raw reader remains lazy. Each block is cropped from the continuous
    file with a padding margin, loaded only for that block, filtered and
    average-referenced on the full EEG montage, epoched using the source-paper
    -1.5..3.5 s epoch, CSD transformed, then cropped to the non-overlapping
    0.1..1.9 s post-item interval used for connectivity. The resulting block
    epochs are concatenated for reuse under all outer-fold channel templates.
    """
    import mne

    from .preprocessing import apply_average_reference, apply_source_paper_csd

    if padding_seconds <= 0:
        raise ValueError("padding_seconds must be positive")
    if source_epoch[0] >= source_epoch[1] or analysis_window[0] >= analysis_window[1]:
        raise ValueError("Invalid source epoch or analysis window")
    if analysis_window[0] < source_epoch[0] or analysis_window[1] > source_epoch[1]:
        raise ValueError("Analysis window must lie within the source-paper epoch")

    items = item_metadata(events, participant_id)
    available_blocks = sorted(items.block.astype(int).unique().tolist())
    use_blocks = available_blocks if blocks is None else [int(x) for x in blocks]
    if not use_blocks or len(use_blocks) != len(set(use_blocks)):
        raise ValueError("blocks must be non-empty and unique")
    unknown = set(use_blocks) - set(available_blocks)
    if unknown:
        raise ValueError(f"{participant_id}: requested blocks absent from events: {sorted(unknown)}")

    sfreq = float(raw.info["sfreq"])
    block_epochs = []
    diagnostics: dict[int, dict[str, int | float]] = {}
    padding_samples = int(round(padding_seconds * sfreq))

    for block in use_blocks:
        block_items = items.loc[items.block == block]
        event_samples = np.rint(
            pd.to_numeric(block_items["sample"], errors="raise").to_numpy(dtype=float)
        ).astype(int)
        start_sample = max(
            int(raw.first_samp), int(event_samples.min()) - padding_samples
        )
        stop_sample = min(
            int(raw.first_samp + raw.n_times),
            int(event_samples.max()) + padding_samples + 1,
        )
        if stop_sample <= start_sample:
            raise ValueError(f"{participant_id} block {block}: empty padded signal segment")

        # MNE crop times are relative to the first sample; tmax is inclusive.
        segment = raw.copy().crop(
            tmin=(start_sample - raw.first_samp) / sfreq,
            tmax=(stop_sample - raw.first_samp - 1) / sfreq,
            include_tmax=True,
        )
        try:
            segment.load_data()
            segment.filter(1.0, 45.0, picks="eeg", verbose="ERROR")
            apply_average_reference(segment)
            selected = select_balanced_item_events(
                events,
                participant_id,
                blocks=[block],
                seed=seed,
                common_positions=(1, 2, 3, 4, 5),
                trials_per_length=2,
            )
            epochs = make_epochs(
                segment,
                selected,
                tmin=source_epoch[0],
                tmax=source_epoch[1],
            )
            epochs = apply_source_paper_csd(epochs)
            epochs.crop(tmin=analysis_window[0], tmax=analysis_window[1])
            if epochs.metadata is None or len(epochs.metadata) != len(epochs):
                raise RuntimeError(
                    f"{participant_id} block {block}: epoch metadata misaligned"
                )
            block_epochs.append(epochs)
            diagnostics[block] = {
                "segment_start_sample": start_sample,
                "segment_stop_sample_exclusive": stop_sample,
                "n_selected_events": len(selected),
                "n_retained_epochs": len(epochs),
                "n_eeg_channels": len(epochs.ch_names),
            }
        finally:
            segment.close()

    combined = (
        block_epochs[0]
        if len(block_epochs) == 1
        else mne.concatenate_epochs(block_epochs, add_offset=True)
    )
    return combined, diagnostics
