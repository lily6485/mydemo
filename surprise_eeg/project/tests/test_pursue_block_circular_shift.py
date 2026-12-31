import numpy as np
import pandas as pd
import pytest

from scripts.erp_core_model_cv import fit_fold, metric
from scripts.pursue_loso_model_cv import make_pursue_nuisance, parse_bool_series
from scripts.pursue_block_circular_shift import (
    PREDICTORS,
    circular_shift_predictors,
    build_block_shift_plan,
    shift_predictor_matrix,
    validate_complete_blocks,
    build_family_context,
    evaluate_family_fast,
    FAMILIES,
    METRICS,
    make_pursue_nuisance_sparse,
    materialize_fold_nuisance,
    verify_checkpoint_compatibility,
    finite_metric_difference,
)


def make_raw(n_subjects=2):
    rows = []
    rng = np.random.default_rng(20261229)
    for s in range(n_subjects):
        subject = f"sub-{s+1:04d}"
        for block in range(1, 6):
            for trial in range((block - 1) * 40 + 1, block * 40 + 1):
                row = {
                    "subject": subject,
                    "candidate_block_index_from_digit1_runs": block,
                    "candidate_task_trial_index": trial,
                    "block": block,
                    "trial": trial,
                    "included_primary": trial % 7 != 0,
                    "CzPz_mean_300_600_uV": float(rng.normal()),
                    "target_status": "rare_target" if trial % 5 == 0 else "frequent_nontarget",
                    "physical_category_index": (trial + block) % 5 + 1,
                    "rt_s": 0.3 + trial / 1000,
                    "same_category_as_previous": int(trial > 1 and trial % 5 == 1),
                }
                for j, name in enumerate(PREDICTORS):
                    row[name] = float(rng.normal())
                rows.append(row)
    return pd.DataFrame(rows)


def test_finite_metric_difference_skips_empty_mask_without_zero_substitution():
    y = np.array([1.0, 2.0, 3.0])
    prediction = np.array([1.5, 2.5, 3.5])
    baseline = np.array([1.0, 2.0, 3.0])
    assert finite_metric_difference(y, baseline, prediction, np.zeros(3, dtype=bool)) is None
    assert finite_metric_difference(y, baseline, baseline) == 0.0
    assert finite_metric_difference(y, baseline, prediction) == pytest.approx(-0.25)


def test_validate_requires_complete_original_five_by_forty_blocks():
    raw = make_raw()
    validate_complete_blocks(raw)
    with pytest.raises(ValueError, match="40 consecutive original trials"):
        validate_complete_blocks(raw.drop(raw.index[0]))


def test_circular_shift_rotates_predictors_jointly_inside_each_block_only():
    raw = make_raw()
    rng = np.random.default_rng(42)
    shifted, offsets = circular_shift_predictors(raw, rng)
    assert len(offsets) == 10
    assert all(1 <= row["offset_trials"] <= 39 for row in offsets)
    identity = [
        "subject", "candidate_block_index_from_digit1_runs",
        "candidate_task_trial_index", "included_primary",
    ]
    pd.testing.assert_frame_equal(shifted[identity], raw[identity])
    for (subject, block), original in raw.groupby(
        ["subject", "candidate_block_index_from_digit1_runs"]
    ):
        result = shifted[
            shifted.subject.eq(subject)
            & shifted.candidate_block_index_from_digit1_runs.eq(block)
        ].sort_values("candidate_task_trial_index")
        original = original.sort_values("candidate_task_trial_index")
        offset = next(
            x["offset_trials"] for x in offsets
            if x["subject"] == subject and x["block"] == block
        )
        expected = np.roll(original[PREDICTORS].to_numpy(float), offset, axis=0)
        assert np.array_equal(result[PREDICTORS].to_numpy(float), expected)


def test_cached_matrix_shift_matches_dataframe_shift_and_rng_draw_order():
    raw = make_raw()
    plan = build_block_shift_plan(raw)
    matrix, matrix_offsets = shift_predictor_matrix(
        raw, np.random.default_rng(20261229), plan
    )
    shifted, dataframe_offsets = circular_shift_predictors(
        raw, np.random.default_rng(20261229)
    )
    assert matrix_offsets == dataframe_offsets
    np.testing.assert_array_equal(
        matrix, shifted[PREDICTORS].to_numpy(dtype=float)
    )


def test_rotation_does_not_change_excluded_trials_or_inclusion_mask():
    raw = make_raw()
    shifted, _ = circular_shift_predictors(raw, np.random.default_rng(7))
    assert shifted.included_primary.equals(raw.included_primary)
    excluded = ~raw.included_primary
    assert int(excluded.sum()) > 0
    assert len(shifted) == len(raw)
    # Values in excluded positions are still part of the rotated complete block.
    assert shifted.loc[excluded, PREDICTORS].notna().all().all()


def test_shift_is_reproducible_from_fixed_seed():
    raw = make_raw()
    a, offsets_a = circular_shift_predictors(raw, np.random.default_rng(20261229))
    b, offsets_b = circular_shift_predictors(raw, np.random.default_rng(20261229))
    pd.testing.assert_frame_equal(a, b)
    assert offsets_a == offsets_b


def test_sparse_nuisance_builder_matches_frozen_dense_builder():
    raw = make_raw(n_subjects=3)
    train = raw[raw.subject.ne("sub-0003")].copy()
    test = raw[raw.subject.eq("sub-0003")].copy()
    for include_same in (False, True):
        dense_tr, dense_te, dense_median, dense_columns = make_pursue_nuisance(
            train, test, include_same_category=include_same
        )
        sparse_tr, sparse_te, sparse_median, sparse_columns = make_pursue_nuisance_sparse(
            train, test, include_same_category=include_same
        )
        np.testing.assert_array_equal(sparse_tr.toarray(), dense_tr)
        np.testing.assert_array_equal(sparse_te.toarray(), dense_te)
        assert sparse_median == dense_median
        assert sparse_columns == dense_columns


def make_checkpoint_probe_fixture(raw, seed=20261229, reps=3):
    included = raw[parse_bool_series(raw.included_primary)].copy()
    included["physical_category_index"] = pd.to_numeric(
        included.physical_category_index, errors="coerce"
    )
    included = included[included.physical_category_index.notna()].copy()
    contexts = {
        family: build_family_context(included, family, min_subjects=2)
        for family in FAMILIES
    }
    plan = build_block_shift_plan(raw)
    rng = np.random.default_rng(seed)
    simulation_rows, offset_audit = [], []
    for iteration in range(1, reps + 1):
        shifted, offsets = shift_predictor_matrix(raw, rng, plan)
        offset_audit.append({
            "iteration": iteration,
            "offsets_sha256": __import__("hashlib").sha256(
                __import__("json").dumps(offsets, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        })
        for family, context in contexts.items():
            positions = raw.index.get_indexer(context["row_indices"])
            model_positions = [PREDICTORS.index(name) for name in context["models"]]
            X = shifted[np.ix_(positions, model_positions)]
            for row in evaluate_family_fast(context, X):
                row["iteration"] = iteration
                simulation_rows.append(row)
    checkpoint = {
        "seed": seed, "reps": reps, "raw_rows": len(raw),
        "raw_subjects": int(raw.subject.nunique()),
        "next_iteration": reps + 1,
        "simulation_rows": simulation_rows,
        "offset_audit": offset_audit,
    }
    return contexts, plan, checkpoint


def test_checkpoint_compatibility_probe_accepts_row_reordering():
    raw = make_raw(n_subjects=3)
    contexts, _, checkpoint = make_checkpoint_probe_fixture(raw)
    reordered = raw.sample(frac=1, random_state=123).reset_index(drop=True)
    included = reordered[parse_bool_series(reordered.included_primary)].copy()
    included["physical_category_index"] = pd.to_numeric(
        included.physical_category_index, errors="coerce"
    )
    included = included[included.physical_category_index.notna()].copy()
    contexts_reordered = {
        family: build_family_context(included, family, min_subjects=2)
        for family in FAMILIES
    }
    plan_reordered = build_block_shift_plan(reordered)
    probes = verify_checkpoint_compatibility(
        reordered, contexts_reordered, plan_reordered, checkpoint,
        seed=20261229, through_iteration=3, n_probes=3,
    )
    assert probes == [1, 2, 3]


def test_checkpoint_compatibility_probe_rejects_changed_outcome():
    raw = make_raw(n_subjects=3)
    _, _, checkpoint = make_checkpoint_probe_fixture(raw)
    changed = raw.copy()
    row = changed.index[changed.included_primary][0]
    changed.loc[row, "CzPz_mean_300_600_uV"] += 0.25
    included = changed[parse_bool_series(changed.included_primary)].copy()
    included["physical_category_index"] = pd.to_numeric(
        included.physical_category_index, errors="coerce"
    )
    included = included[included.physical_category_index.notna()].copy()
    contexts_changed = {
        family: build_family_context(included, family, min_subjects=2)
        for family in FAMILIES
    }
    plan_changed = build_block_shift_plan(changed)
    with pytest.raises(ValueError, match="numerical parity failed"):
        verify_checkpoint_compatibility(
            changed, contexts_changed, plan_changed, checkpoint,
            seed=20261229, through_iteration=3, n_probes=3,
        )


def slow_reference(data, family):
    spec = FAMILIES[family]
    models = spec["models"]
    d = data.copy()
    d["target"] = d["target_status"].astype(str).eq("rare_target")
    d["y"] = pd.to_numeric(d["CzPz_mean_300_600_uV"], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["y", "physical_category_index"] + models).reset_index(drop=True)
    rows = []
    for held in sorted(d.subject.astype(str).unique()):
        test_mask = d.subject.astype(str).eq(held).to_numpy()
        train_mask = ~test_mask
        train_d, test_d = d.loc[train_mask], d.loc[test_mask]
        ntr, nte, _, _ = make_pursue_nuisance(
            train_d, test_d,
            include_same_category=spec["include_same_category_nuisance"],
        )
        train = {"N": ntr, "y": train_d.y.to_numpy(float),
                 "target": train_d.target.to_numpy(bool)}
        test = {"N": nte, "y": test_d.y.to_numpy(float),
                "target": test_d.target.to_numpy(bool)}
        for model in models:
            train[model] = train_d[model].to_numpy(float)
            test[model] = test_d[model].to_numpy(float)
        results, _ = fit_fold(train, test, models)
        baseline = results[spec["baseline"]][0]
        null = results["nuisance_only"][0]
        y = test["y"]
        target = test["target"]
        non = ~target
        for model in models:
            result = results[model]
            if result is None:
                continue
            pred, observed = result
            rows.append({
                "model": model,
                "delta_vs_baseline_all": metric(observed, baseline) - metric(observed, pred),
                "delta_vs_baseline_target": metric(observed, baseline, target) - metric(observed, pred, target),
                "delta_vs_baseline_nontarget": metric(observed, baseline, non) - metric(observed, pred, non),
                "improvement_vs_null_all": metric(observed, null) - metric(observed, pred),
            })
    out = {}
    frame = pd.DataFrame(rows)
    for model in models:
        g = frame[frame.model.eq(model)]
        out[model] = {name: float(g[name].mean()) for name in METRICS}
    return out


@pytest.mark.parametrize("family", ["target_status", "physical_category"])
def test_compact_fold_nuisance_matches_frozen_dense_builder(family):
    raw = make_raw(n_subjects=3)
    included = raw[parse_bool_series(raw.included_primary)].copy()
    included["physical_category_index"] = pd.to_numeric(
        included.physical_category_index, errors="coerce"
    )
    included = included[included.physical_category_index.notna()].copy()
    context = build_family_context(included, family, min_subjects=2)
    spec = FAMILIES[family]
    for fold in context["folds"]:
        train = context["data"].iloc[fold["train_idx"]]
        test = context["data"].iloc[fold["test_idx"]]
        expected_tr, expected_te, expected_median, expected_columns = make_pursue_nuisance(
            train, test,
            include_same_category=spec["include_same_category_nuisance"],
        )
        actual_tr, actual_te = materialize_fold_nuisance(context, fold)
        np.testing.assert_array_equal(actual_tr.toarray(), expected_tr)
        np.testing.assert_array_equal(actual_te.toarray(), expected_te)
        assert fold["rt_median"] == expected_median
        assert fold["columns"] == expected_columns
        assert "Ntr" not in fold and "Nte" not in fold


@pytest.mark.parametrize("family", ["target_status", "physical_category"])
def test_selected_metric_evaluation_matches_full_and_omits_other_metrics(family):
    raw = make_raw(n_subjects=3)
    included = raw[parse_bool_series(raw.included_primary)].copy()
    included["physical_category_index"] = pd.to_numeric(
        included.physical_category_index, errors="coerce"
    )
    included = included[included.physical_category_index.notna()].copy()
    context = build_family_context(included, family, min_subjects=2)
    X = raw.loc[context["row_indices"], context["models"]].to_numpy(float)
    full = evaluate_family_fast(context, X)
    selected = evaluate_family_fast(
        context, X,
        metric_names=("delta_vs_baseline_nontarget",),
        emit_diagnostics=False,
    )
    assert len(selected) == len(full)
    for full_row, selected_row in zip(full, selected):
        assert selected_row["model"] == full_row["model"]
        assert selected_row["delta_vs_baseline_nontarget"] == pytest.approx(
            full_row["delta_vs_baseline_nontarget"], rel=1e-12, abs=1e-12
        )
        assert selected_row["n_subjects_delta_vs_baseline_nontarget"] == (
            full_row["n_subjects_delta_vs_baseline_nontarget"]
        )
        assert "delta_vs_baseline_all" not in selected_row
        assert "delta_vs_baseline_target" not in selected_row
        assert "improvement_vs_null_all" not in selected_row


@pytest.mark.parametrize("family", ["target_status", "physical_category"])
def test_fast_sufficient_statistics_match_frozen_fit_fold(family):
    raw = make_raw(n_subjects=3)
    included = raw[parse_bool_series(raw.included_primary)].copy()
    included["physical_category_index"] = pd.to_numeric(
        included.physical_category_index, errors="coerce"
    )
    included = included[included.physical_category_index.notna()].copy()
    context = build_family_context(included, family, min_subjects=2)
    X = raw.loc[context["row_indices"], context["models"]].to_numpy(float)
    fast_rows = evaluate_family_fast(context, X)
    slow = slow_reference(included, family)
    for row in fast_rows:
        for name in METRICS:
            assert np.isclose(row[name], slow[row["model"]][name], rtol=1e-8, atol=1e-8), (
                family, row["model"], name, row[name], slow[row["model"]][name]
            )
