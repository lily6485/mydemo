import pandas as pd
import pytest

from cogsci_network_stability.fold_local_extraction import run_fold_local_extraction


def test_outer_fold_runner_fits_template_only_on_train_and_marks_roles():
    ids = [f"sub-{i:02d}" for i in range(10)]
    inventory = {pid: [f"E{i}" for i in range(10)] for pid in ids}
    inventory[ids[0]] = [f"E{i}" for i in range(10)] + ["HELDOUT_ONLY"]
    calls = []

    def extract(pid, channels, fold_id):
        calls.append((pid, channels, fold_id))
        return pd.DataFrame({"participant_id": [pid], "feature": [len(channels)]})

    folds = run_fold_local_extraction(ids, inventory, extract, n_splits=5, min_channels=8)
    assert len(folds) == 5
    assert len(calls) == len(ids) * len(folds)
    heldout_seen = []
    for fold in folds:
        assert "HELDOUT_ONLY" not in fold.template.channels
        assert set(fold.features.outer_role) == {"training", "heldout"}
        assert set(fold.features.channel_template_scope) == {"outer_training_fold_channel_intersection"}
        heldout_seen.extend(fold.heldout_participants)
    assert sorted(heldout_seen) == sorted(ids)


def test_runner_fails_if_heldout_lacks_train_template_channel():
    ids = [f"p{i}" for i in range(6)]
    inventory = {pid: [f"C{i}" for i in range(8)] for pid in ids}
    inventory[ids[0]] = [f"C{i}" for i in range(7)]

    def extract(pid, channels, fold_id):
        return pd.DataFrame({"participant_id": [pid]})

    with pytest.raises(ValueError, match="lacks fold-template channels"):
        run_fold_local_extraction(ids, inventory, extract, n_splits=3, min_channels=7)


def test_runner_rejects_mislabeled_extractor_output():
    ids = [f"p{i}" for i in range(6)]
    inventory = {pid: [f"C{i}" for i in range(8)] for pid in ids}

    def extract(pid, channels, fold_id):
        return pd.DataFrame({"participant_id": ["wrong-id"]})

    with pytest.raises(ValueError, match="mislabelled"):
        run_fold_local_extraction(ids, inventory, extract, n_splits=3, min_channels=8)
