import pandas as pd
import pytest

from cogsci_network_stability.modeling import paired_split_half_reliability


def test_reliability_rejects_duplicate_half_rows():
    frame = pd.DataFrame(
        {
            "participant_id": ["s1", "s1", "s1"],
            "split_scheme": ["odd_even"] * 3,
            "source_half": ["A", "A", "B"],
            "feature": [0.1, 0.2, 0.3],
        }
    )
    with pytest.raises(ValueError, match="exactly one row"):
        paired_split_half_reliability(frame, "feature", n_boot=20)


def test_reliability_rejects_unknown_half_label():
    frame = pd.DataFrame(
        {
            "participant_id": ["s1", "s1"],
            "split_scheme": ["odd_even"] * 2,
            "source_half": ["A", "C"],
            "feature": [0.1, 0.2],
        }
    )
    with pytest.raises(ValueError, match="Unexpected source_half"):
        paired_split_half_reliability(frame, "feature", n_boot=20)


def test_reliability_returns_paired_participant_count():
    frame = pd.DataFrame(
        {
            "participant_id": [f"s{i}" for i in range(6) for _ in range(2)],
            "split_scheme": ["odd_even"] * 12,
            "source_half": ["A", "B"] * 6,
            "feature": [0.1, 0.2, 0.3, 0.5, 0.2, 0.4, 0.4, 0.7, 0.5, 0.9, 0.6, 1.0],
        }
    )
    result = paired_split_half_reliability(frame, "feature", n_boot=100)
    assert result["odd_even"]["n_participants"] == 6
    assert result["odd_even"]["pearson_r"] is not None
