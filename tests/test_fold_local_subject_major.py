from contextlib import contextmanager

import pandas as pd

from cogsci_network_stability.fold_local_subject_major import (
    run_subject_major_fold_extraction,
)


def test_subject_major_opens_each_participant_once_and_runs_each_fold():
    ids = [f"sub-{i:03d}" for i in range(10)]
    inventories = {pid: ["Fz", "Cz", "Pz"] for pid in ids}
    opened = []
    extracted = []

    @contextmanager
    def open_participant(pid):
        opened.append(pid)
        try:
            yield {"participant_id": pid}
        finally:
            pass

    def extract(pid, prepared, channels, fold_id):
        assert prepared["participant_id"] == pid
        assert channels == ("Fz", "Cz", "Pz")
        extracted.append((pid, fold_id))
        return pd.DataFrame({"participant_id": [pid], "feature": [fold_id]})

    folds = run_subject_major_fold_extraction(
        ids, inventories, open_participant, extract, n_splits=5, min_channels=3
    )

    assert opened == ids
    assert len(extracted) == len(ids) * 5
    assert [fold.fold_id for fold in folds] == [1, 2, 3, 4, 5]
    assert all(len(fold.features) == len(ids) for fold in folds)
    assert all(
        set(fold.features.loc[fold.features.outer_role == "heldout", "participant_id"])
        == set(fold.heldout_participants)
        for fold in folds
    )


def test_subject_major_rejects_missing_inventory():
    try:
        run_subject_major_fold_extraction(
            ["sub-001", "sub-002"],
            {"sub-001": ["Fz", "Cz", "Pz"]},
            lambda _: None,
            lambda *_: pd.DataFrame(),
            n_splits=2,
            min_channels=3,
        )
    except ValueError as exc:
        assert "Missing channel inventories" in str(exc)
    else:
        raise AssertionError("Expected missing inventory validation")


def test_subject_major_fits_spatial_template_inside_each_training_fold():
    ids = [f"sub-{i:03d}" for i in range(10)]
    inventories = {pid: ["Fz", "Cz", "Pz"] for pid in ids}
    positions = {
        pid: {
            "Fz": [0, 50, 60 + i],
            "Cz": [0, 0, 85 + i],
            "Pz": [0, -50, 60 + i],
        }
        for i, pid in enumerate(ids)
    }
    systems = {pid: "CTF" for pid in ids}
    units = {pid: "mm" for pid in ids}
    opened = []

    @contextmanager
    def open_participant(pid):
        opened.append(pid)
        yield {"participant_id": pid}

    def extract(pid, prepared, channels, fold_id):
        return pd.DataFrame({"participant_id": [pid], "feature": [fold_id]})

    folds = run_subject_major_fold_extraction(
        ids, inventories, open_participant, extract,
        n_splits=5, min_channels=3, random_state=11,
        participant_ids_to_process=[ids[0]],
        electrode_positions=positions,
        coordinate_systems=systems,
        coordinate_units=units,
    )
    assert opened == [ids[0]]
    assert all(fold.spatial_template is not None for fold in folds)
    assert all(fold.spatial_template.training_participants == fold.training_participants for fold in folds)
    assert all("spatial_template_max_deviation_mm" in fold.features for fold in folds)
    assert sum(ids[0] in fold.heldout_participants for fold in folds) == 1
