"""Outer-fold orchestration for leakage-safe channel harmonization + extraction.

Accepts the expensive EEG extractor as a callback so fold membership and
provenance can be tested without raw EEG files. This is channel intersection,
not a learned spatial network template.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import pandas as pd
from sklearn.model_selection import GroupKFold

from .fold_local import FoldLocalChannelTemplate


@dataclass(frozen=True)
class FoldExtraction:
    fold_id: int
    training_participants: tuple[str, ...]
    heldout_participants: tuple[str, ...]
    template: FoldLocalChannelTemplate
    features: pd.DataFrame


def run_fold_local_extraction(
    participant_ids: Sequence[str],
    channel_inventory: Mapping[str, Sequence[str]],
    extract_participant: Callable[[str, tuple[str, ...], int], pd.DataFrame],
    *,
    n_splits: int = 5,
    min_channels: int = 8,
) -> list[FoldExtraction]:
    """Fit on outer-train IDs, then extract all participants under frozen channels."""
    ids = tuple(str(x) for x in participant_ids)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if len(ids) != len(set(ids)) or len(ids) < n_splits:
        raise ValueError("participant_ids must be unique and at least n_splits long")
    if set(ids) - set(channel_inventory):
        raise ValueError(f"Missing channel inventories: {sorted(set(ids) - set(channel_inventory))}")

    splitter = GroupKFold(n_splits=n_splits)
    results: list[FoldExtraction] = []
    test_seen: list[str] = []
    for fold_id, (train_idx, test_idx) in enumerate(
        splitter.split([0] * len(ids), groups=ids), start=1
    ):
        train_ids = tuple(ids[i] for i in train_idx)
        test_ids = tuple(ids[i] for i in test_idx)
        template = FoldLocalChannelTemplate.fit(
            channel_inventory, train_ids, min_channels=min_channels
        )
        template.assert_fold_membership(train_ids, test_ids)
        rows: list[pd.DataFrame] = []
        for participant_id in (*train_ids, *test_ids):
            template.indices(participant_id, channel_inventory[participant_id])
            frame = extract_participant(participant_id, template.channels, fold_id)
            if "participant_id" not in frame or set(frame.participant_id.astype(str)) != {participant_id}:
                raise ValueError(f"Extractor returned mislabelled rows for {participant_id}")
            part = frame.copy()
            part["outer_fold_id"] = fold_id
            part["outer_role"] = "heldout" if participant_id in test_ids else "training"
            part["channel_template_scope"] = "outer_training_fold_channel_intersection"
            part["channel_template_training_n"] = len(train_ids)
            part["channel_template_channels"] = ",".join(template.channels)
            rows.append(part)
        combined = pd.concat(rows, ignore_index=True)
        if set(combined.loc[combined.outer_role == "heldout", "participant_id"].astype(str)) != set(test_ids):
            raise RuntimeError("Not all held-out participants received fold features")
        results.append(FoldExtraction(fold_id, train_ids, test_ids, template, combined))
        test_seen.extend(test_ids)
    if sorted(test_seen) != sorted(ids) or len(test_seen) != len(set(test_seen)):
        raise RuntimeError("Each participant must appear in exactly one outer test fold")
    return results
