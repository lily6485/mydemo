import pytest

from cogsci_network_stability.fold_local import FoldLocalChannelTemplate
from cogsci_network_stability.spatial_template import FoldLocalSpatialTemplate


def test_spatial_template_is_fitted_only_on_channel_template_training_ids():
    ids = ("sub-001", "sub-002")
    channels = {"sub-001": ["Fz", "Cz", "Pz"], "sub-002": ["Fz", "Cz", "Pz"], "sub-003": ["Fz", "Cz", "Pz"]}
    channel_template = FoldLocalChannelTemplate.fit(channels, ids, min_channels=3)
    coords = {
        pid: {"Fz": [0, 50, 60 + offset], "Cz": [0, 0, 85 + offset], "Pz": [0, -50, 60 + offset]}
        for pid, offset in [("sub-001", 0), ("sub-002", 2), ("sub-003", 100)]
    }
    template = FoldLocalSpatialTemplate.fit(
        channel_template, coords,
        {pid: "CTF" for pid in coords},
        {pid: "mm" for pid in coords},
        ids,
    )
    assert template.channels == ("Fz", "Cz", "Pz")
    assert template.training_participants == ids
    assert template.positions_mm[0] == (0.0, 50.0, 61.0)
    heldout = template.compare_participant("sub-003", coords["sub-003"], "CTF", "mm")
    assert heldout["max_distance_mm"] == pytest.approx(99.0)


def test_spatial_template_rejects_mixed_coordinate_system_or_missing_channels():
    ids = ("sub-001", "sub-002")
    channels = {pid: ["Fz", "Cz", "Pz"] for pid in ids}
    channel_template = FoldLocalChannelTemplate.fit(channels, ids, min_channels=3)
    coords = {pid: {name: [0, 0, i] for i, name in enumerate(("Fz", "Cz", "Pz"))} for pid in ids}
    with pytest.raises(ValueError, match="coordinate system"):
        FoldLocalSpatialTemplate.fit(
            channel_template, coords,
            {"sub-001": "CTF", "sub-002": "MNI"},
            {"sub-001": "mm", "sub-002": "mm"},
            ids,
        )
    with pytest.raises(ValueError, match="missing template channels"):
        FoldLocalSpatialTemplate.fit(
            channel_template, {"sub-001": coords["sub-001"], "sub-002": {"Fz": [0, 0, 1]}},
            {pid: "CTF" for pid in ids}, {pid: "mm" for pid in ids}, ids,
        )
