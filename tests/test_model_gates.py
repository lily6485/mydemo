import pandas as pd
import pytest

from cogsci_network_stability.modeling import (
    paired_split_half_reliability,
    validate_confirmatory_feature_provenance,
)


def test_confirmatory_gate_requires_fold_local_template_marker():
    with pytest.raises(ValueError, match="lacks spatial_template_scope"):
        validate_confirmatory_feature_provenance(pd.DataFrame({"participant_id": ["s1"]}))


def test_confirmatory_gate_rejects_full_cohort_metadata_intersection():
    frame = pd.DataFrame({"spatial_template_scope": ["global_metadata_intersection_all_eligible_development_only"]})
    with pytest.raises(ValueError, match="outer_training_fold"):
        validate_confirmatory_feature_provenance(frame)


def test_confirmatory_gate_does_not_trust_a_provenance_label_without_foldwise_feature_generation():
    frame = pd.DataFrame({"spatial_template_scope": ["outer_training_fold", "outer_training_fold"]})
    with pytest.raises(ValueError, match="does not regenerate network features"):
        validate_confirmatory_feature_provenance(frame)


def test_split_half_reliability_keeps_both_halves_paired_by_participant():
    rows = []
    for i in range(20):
        rows.extend(
            [
                {"participant_id": f"s{i}", "split_scheme": "odd_even", "source_half": "A", "stability": float(i)},
                {"participant_id": f"s{i}", "split_scheme": "odd_even", "source_half": "B", "stability": float(i) + (0.05 if i % 2 else -0.05)},
            ]
        )
    result = paired_split_half_reliability(pd.DataFrame(rows), "stability", n_boot=200, seed=4)
    assert result["odd_even"]["n_participants"] == 20
    assert result["odd_even"]["pearson_r"] > 0.99
    assert result["odd_even"]["n_boot_valid"] >= 180
    assert result["odd_even"]["ci95"][0] <= result["odd_even"]["pearson_r"] <= result["odd_even"]["ci95"][1]
