"""Fold-local channel-template utilities.

The template is the intersection of named channels available in outer-training
participants only. Held-out participants are transformed using that frozen
template and may not influence its membership or ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class FoldLocalChannelTemplate:
    """Immutable ordered channel template learned from training participants."""

    channels: tuple[str, ...]
    training_participants: tuple[str, ...]

    @property
    def edge_pairs(self) -> tuple[tuple[str, str], ...]:
        """Ordered undirected edge basis matching the upper triangle of the template."""
        return tuple(
            (self.channels[i], self.channels[j])
            for i in range(len(self.channels))
            for j in range(i + 1, len(self.channels))
        )

    @classmethod
    def fit(
        cls,
        channel_inventory: Mapping[str, Sequence[str]],
        training_participants: Sequence[str],
        *,
        min_channels: int = 8,
    ) -> "FoldLocalChannelTemplate":
        if min_channels < 1:
            raise ValueError("min_channels must be >= 1")
        train_ids = tuple(str(x) for x in training_participants)
        if not train_ids or len(train_ids) != len(set(train_ids)):
            raise ValueError("training_participants must be non-empty and unique")
        missing = set(train_ids).difference(channel_inventory)
        if missing:
            raise ValueError(f"Missing channel inventory for training participants: {sorted(missing)}")

        inventories: list[set[str]] = []
        for participant in train_ids:
            names = [str(x) for x in channel_inventory[participant]]
            if not names or len(names) != len(set(names)):
                raise ValueError(f"{participant}: channel names must be non-empty and unique")
            inventories.append(set(names))

        common = set.intersection(*inventories)
        ordered = tuple(name for name in channel_inventory[train_ids[0]] if name in common)
        if len(ordered) < min_channels:
            raise ValueError(
                f"Training-fold channel intersection has {len(ordered)} channels; "
                f"at least {min_channels} required"
            )
        return cls(channels=ordered, training_participants=train_ids)

    def indices(self, participant_id: str, channel_names: Sequence[str]) -> np.ndarray:
        names = [str(x) for x in channel_names]
        if len(names) != len(set(names)):
            raise ValueError(f"{participant_id}: channel names must be unique")
        lookup = {name: idx for idx, name in enumerate(names)}
        missing = [name for name in self.channels if name not in lookup]
        if missing:
            raise ValueError(
                f"{participant_id}: held-out participant lacks fold-template channels: {missing}"
            )
        return np.asarray([lookup[name] for name in self.channels], dtype=int)

    def transform(
        self, participant_id: str, data: np.ndarray, channel_names: Sequence[str]
    ) -> np.ndarray:
        """Select/reorder the channel axis (epochs x channels x time)."""
        array = np.asarray(data)
        if array.ndim != 3 or array.shape[1] != len(channel_names):
            raise ValueError("data must be epochs x channels x time and match channel_names")
        return array[:, self.indices(participant_id, channel_names), :]

    def assert_fold_membership(
        self, training_participants: Sequence[str], heldout_participants: Sequence[str]
    ) -> None:
        train = tuple(str(x) for x in training_participants)
        test = tuple(str(x) for x in heldout_participants)
        if train != self.training_participants:
            raise ValueError("Template training participants do not match this outer fold")
        overlap = set(train).intersection(test)
        if overlap:
            raise ValueError(f"Outer train/test participants overlap: {sorted(overlap)}")
        if not test:
            raise ValueError("heldout_participants must be non-empty")
