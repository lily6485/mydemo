from pathlib import Path

import yaml

from cogsci_network_stability.splits import block_splits


_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "analysis.yaml"


def test_analysis_config_split_membership_matches_runtime_splitter():
    config = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))
    assert config["splits"]["nine_block"]["odd_even"]["half_a"] == block_splits(9)["odd_even"][0]
    assert config["splits"]["nine_block"]["odd_even"]["half_b"] == block_splits(9)["odd_even"][1]
    assert config["splits"]["nine_block"]["front_back"]["half_a"] == block_splits(9)["front_back"][0]
    assert config["splits"]["nine_block"]["front_back"]["half_b"] == block_splits(9)["front_back"][1]
    assert config["splits"]["eight_block_sensitivity"]["odd_even"]["half_a"] == block_splits(8)["odd_even"][0]
    assert config["splits"]["eight_block_sensitivity"]["odd_even"]["half_b"] == block_splits(8)["odd_even"][1]


def test_analysis_config_predictors_match_extracted_feature_columns():
    config = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))
    assert config["models"]["baseline_covariates"] == [
        "theta_power_db",
        "bad_channel_count",
        "valid_epoch_count",
        "resting_signal_quality",
    ]
    assert config["models"]["core_predictor"] == "memory_network_stability_fisher_z"
    assert config["models"]["negative_control_predictor"] == "passive_network_stability_fisher_z"
