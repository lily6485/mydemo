"""Deterministic participant-level batching for resource-limited EEG runs."""

from __future__ import annotations

import math


def participant_batch(
    participant_ids: list[str], batch_size: int, batch_index: int
) -> tuple[list[str], int]:
    """Return one zero-based participant batch and the total number of batches.

    Input order is preserved so that a manifest plus the original participant
    list fully determines the assignment. Duplicate IDs are rejected because
    they would otherwise be processed twice across batches.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if len(participant_ids) != len(set(participant_ids)):
        raise ValueError("participant_ids must be unique before batching")
    n_batches = math.ceil(len(participant_ids) / batch_size) if participant_ids else 0
    if batch_index < 0 or batch_index >= n_batches:
        raise ValueError(f"batch_index must be in [0, {n_batches - 1}] for this participant list")
    start = batch_index * batch_size
    return participant_ids[start : start + batch_size], n_batches
