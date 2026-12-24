import pytest

from cogsci_network_stability.splits import block_split_manifest, block_splits


def test_nine_block_odd_even_split_uses_all_nine_blocks():
    splits = block_splits(9)
    assert splits["odd_even"] == ([1, 3, 5, 7, 9], [2, 4, 6, 8])
    a, b = splits["odd_even"]
    assert not set(a).intersection(b)
    assert set(a).union(b) == set(range(1, 10))


def test_nine_block_front_back_split_excludes_only_middle_block():
    splits = block_splits(9)
    assert splits["front_back"] == ([1, 2, 3, 4], [6, 7, 8, 9])
    a, b = splits["front_back"]
    assert not set(a).intersection(b)
    assert sorted(set(range(1, 10)) - set(a) - set(b)) == [5]


def test_eight_block_sensitivity_splits_use_all_blocks():
    splits = block_splits(8)
    for a, b in splits.values():
        assert not set(a).intersection(b)
        assert set(a).union(b) == set(range(1, 9))


def test_split_manifest_records_unused_middle_block():
    manifest = block_split_manifest(9)
    assert manifest["odd_even"]["unused_blocks"] == []
    assert manifest["odd_even"]["all_blocks_used_across_halves"] is True
    assert manifest["front_back"]["unused_blocks"] == [5]
    assert manifest["front_back"]["all_blocks_used_across_halves"] is False


def test_unsupported_block_count_fails():
    with pytest.raises(ValueError, match="Only complete 8- or 9-block"):
        block_splits(7)
