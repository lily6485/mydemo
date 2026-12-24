import numpy as np
import pytest

from cogsci_network_stability.fold_local import FoldLocalChannelTemplate


def test_template_uses_training_intersection_and_first_training_order():
    inventory = {
        "sub-1": ["A", "B", "C", "D"],
        "sub-2": ["D", "B", "A", "C", "X"],
        "heldout": ["Z", "C", "A", "B", "D"],
    }
    template = FoldLocalChannelTemplate.fit(inventory, ["sub-1", "sub-2"], min_channels=3)
    assert template.channels == ("A", "B", "C", "D")
    assert template.training_participants == ("sub-1", "sub-2")
    template.assert_fold_membership(["sub-1", "sub-2"], ["heldout"])
    data = np.arange(1 * 5 * 2).reshape(1, 5, 2)
    transformed = template.transform("heldout", data, inventory["heldout"])
    np.testing.assert_array_equal(transformed, data[:, [2, 3, 1, 4], :])


def test_heldout_inventory_cannot_change_fitted_template():
    inventory = {
        "train-a": ["A", "B", "C"],
        "train-b": ["A", "B", "C", "D"],
        "test": ["A", "B", "C", "D", "E"],
    }
    first = FoldLocalChannelTemplate.fit(inventory, ["train-a", "train-b"], min_channels=3)
    inventory["test"] = ["Q", "R"]
    second = FoldLocalChannelTemplate.fit(inventory, ["train-a", "train-b"], min_channels=3)
    assert first.channels == second.channels == ("A", "B", "C")


def test_template_rejects_test_missing_required_channel():
    template = FoldLocalChannelTemplate.fit(
        {"train": ["A", "B", "C"], "train2": ["A", "B", "C"]},
        ["train", "train2"],
        min_channels=3,
    )
    with pytest.raises(ValueError, match="lacks fold-template"):
        template.indices("test", ["A", "B"])


def test_template_rejects_membership_mismatch_and_overlap():
    template = FoldLocalChannelTemplate.fit(
        {"a": ["A", "B"], "b": ["A", "B"]}, ["a", "b"], min_channels=2
    )
    with pytest.raises(ValueError, match="do not match"):
        template.assert_fold_membership(["a"], ["c"])
    with pytest.raises(ValueError, match="overlap"):
        template.assert_fold_membership(["a", "b"], ["b", "c"])


def test_template_rejects_duplicate_channel_names_and_small_intersection():
    with pytest.raises(ValueError, match="unique"):
        FoldLocalChannelTemplate.fit({"a": ["A", "A"]}, ["a"])
    with pytest.raises(ValueError, match="at least"):
        FoldLocalChannelTemplate.fit(
            {"a": ["A", "B"], "b": ["A", "C"]}, ["a", "b"], min_channels=2
        )


def test_template_defines_ordered_upper_triangle_edge_basis():
    template = FoldLocalChannelTemplate.fit(
        {"p1": ["Fz", "Cz", "Pz"], "p2": ["Fz", "Cz", "Pz"]},
        ["p1", "p2"], min_channels=3,
    )
    assert template.edge_pairs == (("Fz", "Cz"), ("Fz", "Pz"), ("Cz", "Pz"))
