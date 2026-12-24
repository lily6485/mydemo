"""Training-fold sensor-space geometry templates from BIDS electrodes.tsv.

The template is a common sensor coordinate basis, not a spatial filter,
source-space atlas, or learned network topology.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .fold_local import FoldLocalChannelTemplate


_UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}


@dataclass(frozen=True)
class FoldLocalSpatialTemplate:
    channels: tuple[str, ...]
    positions_mm: tuple[tuple[float, float, float], ...]
    training_participants: tuple[str, ...]
    coordinate_system: str
    source_units: str

    @classmethod
    def fit(
        cls,
        channel_template: FoldLocalChannelTemplate,
        electrode_positions: Mapping[str, Mapping[str, Sequence[float]]],
        coordinate_systems: Mapping[str, str],
        coordinate_units: Mapping[str, str],
        training_participants: Sequence[str],
    ) -> "FoldLocalSpatialTemplate":
        ids = tuple(str(x) for x in training_participants)
        if ids != channel_template.training_participants:
            raise ValueError("Spatial and channel templates must use identical training participants")
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("training participants must be non-empty and unique")
        missing = set(ids) - set(electrode_positions) | (set(ids) - set(coordinate_systems)) | (set(ids) - set(coordinate_units))
        if missing:
            raise ValueError(f"Missing electrode geometry metadata: {sorted(missing)}")
        systems = {str(coordinate_systems[pid]).strip() for pid in ids}
        units = {str(coordinate_units[pid]).strip().lower() for pid in ids}
        if len(systems) != 1 or not next(iter(systems)):
            raise ValueError("Training participants must share one non-empty coordinate system")
        if len(units) != 1 or next(iter(units)) not in _UNIT_TO_MM:
            raise ValueError(f"Unsupported or inconsistent electrode coordinate units: {sorted(units)}")
        unit = next(iter(units))
        scale = _UNIT_TO_MM[unit]

        per_subject: list[np.ndarray] = []
        for pid in ids:
            lookup = electrode_positions[pid]
            missing_channels = [name for name in channel_template.channels if name not in lookup]
            if missing_channels:
                raise ValueError(f"{pid}: electrode coordinates missing template channels {missing_channels}")
            coords = np.asarray([lookup[name] for name in channel_template.channels], dtype=float)
            if coords.shape != (len(channel_template.channels), 3) or not np.isfinite(coords).all():
                raise ValueError(f"{pid}: electrode coordinates must be finite x/y/z triples")
            per_subject.append(coords * scale)

        median_positions = np.median(np.stack(per_subject, axis=0), axis=0)
        return cls(
            channels=channel_template.channels,
            positions_mm=tuple(tuple(float(v) for v in row) for row in median_positions),
            training_participants=ids,
            coordinate_system=next(iter(systems)),
            source_units=unit,
        )

    def compare_participant(
        self,
        participant_id: str,
        positions: Mapping[str, Sequence[float]],
        coordinate_system: str,
        coordinate_units: str,
    ) -> dict[str, float]:
        if str(coordinate_system).strip() != self.coordinate_system:
            raise ValueError(f"{participant_id}: coordinate system differs from fold template")
        unit = str(coordinate_units).strip().lower()
        if unit not in _UNIT_TO_MM:
            raise ValueError(f"{participant_id}: unsupported coordinate units {coordinate_units!r}")
        missing = [name for name in self.channels if name not in positions]
        if missing:
            raise ValueError(f"{participant_id}: missing electrode coordinates {missing}")
        observed = np.asarray([positions[name] for name in self.channels], dtype=float)
        if observed.shape != (len(self.channels), 3) or not np.isfinite(observed).all():
            raise ValueError(f"{participant_id}: electrode coordinates must be finite x/y/z triples")
        observed *= _UNIT_TO_MM[unit]
        reference = np.asarray(self.positions_mm, dtype=float)
        distances = np.linalg.norm(observed - reference, axis=1)
        return {
            "median_distance_mm": float(np.median(distances)),
            "max_distance_mm": float(np.max(distances)),
            "rms_distance_mm": float(np.sqrt(np.mean(distances**2))),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "channels": list(self.channels),
            "positions_mm": [list(row) for row in self.positions_mm],
            "training_participants": list(self.training_participants),
            "coordinate_system": self.coordinate_system,
            "source_units": self.source_units,
            "fit_method": "channel-wise median electrode coordinates across outer-training participants",
            "scope": "outer_training_fold_sensor_space_geometry",
            "not_a": ["spatial_filter", "source_space_atlas", "learned_network_topology"],
        }
