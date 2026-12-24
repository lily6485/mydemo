import pytest

from cogsci_network_stability.batching import participant_batch


def test_batches_are_ordered_complete_and_non_overlapping():
    participants = [f"sub-{i:03d}" for i in range(1, 66)]
    batches = [participant_batch(participants, 16, i)[0] for i in range(5)]
    flattened = [participant for batch in batches for participant in batch]
    assert [len(batch) for batch in batches] == [16, 16, 16, 16, 1]
    assert flattened == participants
    assert len(flattened) == len(set(flattened))


def test_batch_rejects_duplicate_participants():
    with pytest.raises(ValueError, match="unique"):
        participant_batch(["sub-001", "sub-001"], 1, 0)


@pytest.mark.parametrize("batch_size,batch_index", [(0, 0), (2, -1), (2, 2)])
def test_batch_rejects_invalid_indices(batch_size, batch_index):
    with pytest.raises(ValueError):
        participant_batch(["sub-001", "sub-002", "sub-003"], batch_size, batch_index)
