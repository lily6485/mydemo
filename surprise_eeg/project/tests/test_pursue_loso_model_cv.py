import numpy as np
import pandas as pd

from scripts.pursue_loso_model_cv import make_pursue_nuisance, parse_bool_series


def test_pursue_nuisance_uses_training_only_factor_levels_and_rt_median():
    train = pd.DataFrame({
        "target_status": ["rare_target", "frequent_nontarget", "rare_target"],
        "physical_category_index": [1, 2, 1],
        "block": [1, 1, 2],
        "rt_s": [0.2, 0.4, np.nan],
        "same_category_as_previous": [0, 1, 0],
    })
    test = pd.DataFrame({
        "target_status": ["rare_target", "frequent_nontarget"],
        "physical_category_index": [5, 2],
        "block": [5, 5],
        "rt_s": [np.nan, 0.9],
        "same_category_as_previous": [0, 1],
    })
    x_train, x_test, median, columns = make_pursue_nuisance(
        train, test, include_same_category=True
    )
    assert np.isclose(median, 0.3)
    assert x_train.shape[1] == x_test.shape[1] == len(columns)
    assert "physical_category_index_5" not in columns
    assert "block_5" not in columns
    assert np.isclose(x_test[0, columns.index("rt_s")], 0.3)
    assert np.isclose(x_test[1, columns.index("rt_s")], 0.9)
    assert x_test[0, columns.index("same_category_as_previous")] == 0


def test_pursue_physical_category_family_omits_same_category_nuisance():
    train = pd.DataFrame({
        "target_status": ["rare_target", "frequent_nontarget", "rare_target"],
        "physical_category_index": [1, 2, 1],
        "block": [1, 1, 2],
        "rt_s": [0.2, 0.4, 0.3],
        "same_category_as_previous": [0, 1, 0],
    })
    test = train.iloc[:1].copy()
    _, _, _, columns = make_pursue_nuisance(
        train, test, include_same_category=False
    )
    assert "same_category_as_previous" not in columns


def test_included_primary_boolean_parser_does_not_treat_false_strings_as_true():
    parsed = parse_bool_series(pd.Series(["False", "True", "0", "1", "no", "yes"]))
    assert parsed.tolist() == [False, True, False, True, False, True]
