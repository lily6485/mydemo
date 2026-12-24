"""Participant-major outer-fold extraction.

All fold templates are fitted from metadata before signal access. Each
participant is then opened once and evaluated under every frozen fold template,
so a large annex-backed EEG file need not be downloaded/reloaded once per fold.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, TypeVar

import pandas as pd
from sklearn.model_selection import GroupKFold

from .fold_local import FoldLocalChannelTemplate
from .spatial_template import FoldLocalSpatialTemplate

T = TypeVar("T")


@dataclass(frozen=True)
class SubjectMajorFoldExtraction:
    fold_id: int
    training_participants: tuple[str, ...]
    heldout_participants: tuple[str, ...]
    template: FoldLocalChannelTemplate
    features: pd.DataFrame
    spatial_template: FoldLocalSpatialTemplate | None = None


def run_subject_major_fold_extraction(
    participant_ids: Sequence[str],
    channel_inventory: Mapping[str, Sequence[str]],
    open_participant: Callable[[str], AbstractContextManager[T]],
    extract_under_template: Callable[[str, T, tuple[str, ...], int], pd.DataFrame],
    *,
    n_splits: int = 5,
    min_channels: int = 8,
    random_state: int = 20271223,
    participant_ids_to_process: Sequence[str] | None = None,
    electrode_positions: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    coordinate_systems: Mapping[str, str] | None = None,
    coordinate_units: Mapping[str, str] | None = None,
) -> list[SubjectMajorFoldExtraction]:
    """Open each participant once, extracting them under all outer-fold templates.

    `open_participant` must return a context manager whose exit releases raw
    resources (and may DataLad-drop downloaded content). Template fitting uses
    only the channel inventories of the corresponding outer training IDs.
    """
    ids = tuple(str(x) for x in participant_ids)
    if n_splits < 2 or len(ids) < n_splits or len(ids) != len(set(ids)):
        raise ValueError("participant_ids must be unique and at least n_splits long")
    missing = set(ids) - set(channel_inventory)
    if missing:
        raise ValueError(f"Missing channel inventories: {sorted(missing)}")

    geometry_args = (electrode_positions, coordinate_systems, coordinate_units)
    if any(value is not None for value in geometry_args) and not all(
        value is not None for value in geometry_args
    ):
        raise ValueError("electrode_positions, coordinate_systems, and coordinate_units must be supplied together")
    templates: list[
        tuple[int, tuple[str, ...], tuple[str, ...], FoldLocalChannelTemplate, FoldLocalSpatialTemplate | None]
    ] = []
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fold_id, (train_idx, test_idx) in enumerate(
        splitter.split([0] * len(ids), groups=ids), start=1
    ):
        train_ids = tuple(ids[i] for i in train_idx)
        test_ids = tuple(ids[i] for i in test_idx)
        template = FoldLocalChannelTemplate.fit(
            channel_inventory, train_ids, min_channels=min_channels
        )
        template.assert_fold_membership(train_ids, test_ids)
        spatial_template = None
        if electrode_positions is not None:
            spatial_template = FoldLocalSpatialTemplate.fit(
                template, electrode_positions, coordinate_systems or {},
                coordinate_units or {}, train_ids,
            )
        templates.append((fold_id, train_ids, test_ids, template, spatial_template))

    rows_by_fold: dict[int, list[pd.DataFrame]] = {
        fold_id: [] for fold_id, *_ in templates
    }
    process_ids = ids if participant_ids_to_process is None else tuple(
        str(x) for x in participant_ids_to_process
    )
    unknown_process_ids = set(process_ids) - set(ids)
    if unknown_process_ids or len(process_ids) != len(set(process_ids)):
        raise ValueError(f"Invalid participant_ids_to_process: {sorted(unknown_process_ids)}")

    for participant_id in process_ids:
        with open_participant(participant_id) as prepared:
            for fold_id, train_ids, test_ids, template, spatial_template in templates:
                template.indices(participant_id, channel_inventory[participant_id])
                frame = extract_under_template(
                    participant_id, prepared, template.channels, fold_id
                )
                if (
                    "participant_id" not in frame
                    or set(frame.participant_id.astype(str)) != {participant_id}
                ):
                    raise ValueError(
                        f"Extractor returned mislabelled rows for {participant_id}"
                    )
                part = frame.copy()
                part["outer_fold_id"] = fold_id
                part["outer_role"] = (
                    "heldout" if participant_id in test_ids else "training"
                )
                part["channel_template_scope"] = (
                    "outer_training_fold_channel_intersection"
                )
                part["channel_template_training_n"] = len(train_ids)
                part["channel_template_channels"] = ",".join(template.channels)
                if spatial_template is not None:
                    geometry_qc = spatial_template.compare_participant(
                        participant_id, electrode_positions[participant_id],
                        coordinate_systems[participant_id], coordinate_units[participant_id],
                    )
                    part["spatial_template_scope"] = "outer_training_fold_median_electrode_coordinates"
                    part["spatial_template_coordinate_system"] = spatial_template.coordinate_system
                    part["spatial_template_max_deviation_mm"] = geometry_qc["max_distance_mm"]
                    part["spatial_template_rms_deviation_mm"] = geometry_qc["rms_distance_mm"]
                rows_by_fold[fold_id].append(part)

    results: list[SubjectMajorFoldExtraction] = []
    test_seen: list[str] = []
    for fold_id, train_ids, test_ids, template, spatial_template in templates:
        combined = pd.concat(rows_by_fold[fold_id], ignore_index=True)
        actual_heldout = set(
            combined.loc[combined.outer_role == "heldout", "participant_id"].astype(str)
        )
        expected_processed_heldout = set(test_ids).intersection(process_ids)
        if actual_heldout != expected_processed_heldout:
            raise RuntimeError(f"Fold {fold_id}: held-out participant coverage mismatch")
        results.append(
            SubjectMajorFoldExtraction(
                fold_id, train_ids, test_ids, template, combined, spatial_template
            )
        )
        test_seen.extend(test_ids)
    if process_ids == ids and (
        sorted(test_seen) != sorted(ids) or len(test_seen) != len(set(test_seen))
    ):
        raise RuntimeError("Each participant must appear in exactly one outer test fold")
    return results
