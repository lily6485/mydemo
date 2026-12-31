#!/usr/bin/env python3
"""PURSUE 40-trial within-block circular-shift null simulation.

All frozen candidate-predictor columns are shifted jointly by one independently
sampled non-zero circular offset per subject x block x replicate. The complete
200-row subject sequence is validated and shifted before included_primary is
applied. LOSO fitting reuses the frozen PURSUE nuisance and candidate-model code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import resource
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from scripts.erp_core_model_cv import fit_fold, metric
from scripts.pursue_loso_model_cv import (
    CATEGORY_MODELS,
    TARGET_MODELS,
    make_pursue_nuisance,
    parse_bool_series,
)

PREDICTORS = TARGET_MODELS + CATEGORY_MODELS
FAMILIES = {
    "target_status": {
        "models": TARGET_MODELS,
        "baseline": "inter_event_interval",
        "include_same_category_nuisance": True,
    },
    "physical_category": {
        "models": CATEGORY_MODELS,
        "baseline": "same_category_interval",
        "include_same_category_nuisance": False,
    },
}
METRICS = (
    "delta_vs_baseline_all",
    "delta_vs_baseline_target",
    "delta_vs_baseline_nontarget",
    "improvement_vs_null_all",
)


def finite_metric_difference(
    y: np.ndarray,
    reference_prediction: np.ndarray,
    candidate_prediction: np.ndarray,
    mask: np.ndarray | None = None,
) -> float | None:
    """Return a paired MSE difference only when both masked MSEs are defined."""
    reference_mse = metric(y, reference_prediction, mask)
    candidate_mse = metric(y, candidate_prediction, mask)
    if not np.isfinite(reference_mse) or not np.isfinite(candidate_mse):
        return None
    return float(reference_mse - candidate_mse)


def validate_complete_blocks(raw: pd.DataFrame) -> None:
    required = [
        "subject", "candidate_block_index_from_digit1_runs",
        "candidate_task_trial_index", "included_primary",
        "CzPz_mean_300_600_uV", "target_status",
        "physical_category_index", "rt_s", "same_category_as_previous",
        *PREDICTORS,
    ]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing required trial-level fields: {missing}")
    if raw.empty:
        raise ValueError("The raw PURSUE trial table is empty")
    if raw[["subject", "candidate_block_index_from_digit1_runs",
            "candidate_task_trial_index"]].isna().any().any():
        raise ValueError("Subject/block/trial identifiers must never be missing")

    d = raw.copy()
    d["candidate_block_index_from_digit1_runs"] = pd.to_numeric(
        d["candidate_block_index_from_digit1_runs"], errors="raise"
    ).astype(int)
    d["candidate_task_trial_index"] = pd.to_numeric(
        d["candidate_task_trial_index"], errors="raise"
    ).astype(int)
    for (subject, block), g in d.groupby(
        ["subject", "candidate_block_index_from_digit1_runs"], sort=False
    ):
        trials = sorted(g["candidate_task_trial_index"].tolist())
        if len(g) != 40 or len(set(trials)) != 40 or not np.all(np.diff(trials) == 1):
            raise ValueError(
                f"{subject} block {block} is not exactly 40 consecutive original trials: "
                f"n={len(g)}, trials={trials}"
            )
        if g["subject"].nunique() != 1:
            raise ValueError("A block contains multiple subjects")
        vals = g[PREDICTORS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.isfinite(vals).all():
            raise ValueError(
                f"Candidate predictors contain missing/non-finite values in "
                f"{subject} block {block}"
            )
    blocks_per_subject = d.groupby("subject")[
        "candidate_block_index_from_digit1_runs"
    ].nunique()
    rows_per_subject = d.groupby("subject").size()
    block_labels = d.groupby("subject")[
        "candidate_block_index_from_digit1_runs"
    ].apply(lambda x: set(x.astype(int)))
    if (not blocks_per_subject.eq(5).all()
            or not rows_per_subject.eq(200).all()
            or not block_labels.map(lambda x: x == {1, 2, 3, 4, 5}).all()):
        raise ValueError(
            "Each included subject must retain all five original 40-trial "
            "blocks (200 rows); do not pre-filter exclusions or incomplete trials"
        )


def build_block_shift_plan(raw: pd.DataFrame) -> list[tuple[str, int, np.ndarray]]:
    """Precompute positional row order for every original block exactly once."""
    if not raw.index.is_unique:
        raise ValueError("Raw trial table must have a unique index for block shifting")
    group_cols = ["subject", "candidate_block_index_from_digit1_runs"]
    plan: list[tuple[str, int, np.ndarray]] = []
    for (subject, block), labels in raw.groupby(group_cols, sort=True).groups.items():
        ordered_labels = raw.loc[labels].sort_values(
            "candidate_task_trial_index", kind="stable"
        ).index
        positions = raw.index.get_indexer(ordered_labels)
        if (positions < 0).any():
            raise AssertionError("Could not map original block rows to matrix positions")
        plan.append((str(subject), int(block), positions))
    return plan


def shift_predictor_matrix(
    raw: pd.DataFrame,
    rng: np.random.Generator,
    plan: list[tuple[str, int, np.ndarray]],
) -> tuple[np.ndarray, list[dict]]:
    """Apply one joint non-identity circular shift per precomputed original block."""
    original = raw[PREDICTORS].to_numpy(dtype=float)
    shifted = original.copy()
    offsets: list[dict] = []
    for subject, block, positions in plan:
        offset = int(rng.integers(1, 40))  # exclude identity; offsets 1..39
        shifted[positions] = np.roll(original[positions], shift=offset, axis=0)
        offsets.append({
            "subject": subject,
            "block": block,
            "offset_trials": offset,
        })
    return shifted, offsets


def circular_shift_predictors(
    raw: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    """Jointly rotate all candidate columns within each original 40-trial block."""
    validate_complete_blocks(raw)
    plan = build_block_shift_plan(raw)
    shifted_values, offsets = shift_predictor_matrix(raw, rng, plan)
    shifted = raw.copy(deep=True)
    shifted.loc[:, PREDICTORS] = shifted_values
    # Explicitly prove that the operation did not alter trial identities or flags.
    identity = ["subject", "candidate_block_index_from_digit1_runs",
                "candidate_task_trial_index", "included_primary"]
    if not shifted[identity].equals(raw[identity]):
        raise AssertionError("Circular shifting changed trial identity or inclusion flags")
    return shifted, offsets


def make_pursue_nuisance_sparse(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    include_same_category: bool,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, float, list[str]]:
    """Sparse, exactly train-coded counterpart of make_pursue_nuisance.

    Avoids materializing dense n_trials-by-dummy_columns arrays for every
    held-out participant. Category order follows pandas get_dummies' sorted
    object-category order; test-only levels are ignored, as in reindex.
    """
    categorical = ["target_status", "physical_category_index", "block"]
    missing = [c for c in categorical + ["rt_s"] if c not in train or c not in test]
    if missing:
        raise ValueError(f"Missing PURSUE nuisance columns: {missing}")

    train_parts = [sparse.csr_matrix(
        np.ones((len(train), 1), dtype=np.float64)
    )]
    test_parts = [sparse.csr_matrix(
        np.ones((len(test), 1), dtype=np.float64)
    )]
    columns = ["intercept"]
    for name in categorical:
        tr_values = train[name].astype(str)
        te_values = test[name].astype(str)
        levels = sorted(tr_values.unique().tolist())
        tr_codes = pd.Categorical(tr_values, categories=levels).codes
        te_codes = pd.Categorical(te_values, categories=levels).codes
        tr_rows = np.flatnonzero(tr_codes > 0)
        tr_cols = tr_codes[tr_rows] - 1
        te_rows = np.flatnonzero(te_codes > 0)
        te_cols = te_codes[te_rows] - 1
        n_dummy = max(0, len(levels) - 1)
        train_parts.append(sparse.csr_matrix(
            (np.ones(len(tr_rows)), (tr_rows, tr_cols)),
            shape=(len(train), n_dummy), dtype=np.float64,
        ))
        test_parts.append(sparse.csr_matrix(
            (np.ones(len(te_rows)), (te_rows, te_cols)),
            shape=(len(test), n_dummy), dtype=np.float64,
        ))
        columns.extend(f"{name}_{level}" for level in levels[1:])

    rt_train = pd.to_numeric(train["rt_s"], errors="coerce")
    rt_test = pd.to_numeric(test["rt_s"], errors="coerce")
    rt_median = float(rt_train.median()) if rt_train.notna().any() else 0.0
    tr_rt = rt_train.fillna(rt_median).to_numpy(float)
    te_rt = rt_test.fillna(rt_median).to_numpy(float)
    train_parts.append(sparse.csr_matrix(tr_rt.reshape(-1, 1)))
    test_parts.append(sparse.csr_matrix(te_rt.reshape(-1, 1)))
    columns.append("rt_s")

    if include_same_category:
        tr_same = pd.to_numeric(
            train["same_category_as_previous"], errors="coerce"
        ).fillna(0).to_numpy(float)
        te_same = pd.to_numeric(
            test["same_category_as_previous"], errors="coerce"
        ).fillna(0).to_numpy(float)
        train_parts.append(sparse.csr_matrix(tr_same.reshape(-1, 1)))
        test_parts.append(sparse.csr_matrix(te_same.reshape(-1, 1)))
        columns.append("same_category_as_previous")

    return (
        sparse.hstack(train_parts, format="csr", dtype=np.float64),
        sparse.hstack(test_parts, format="csr", dtype=np.float64),
        rt_median,
        columns,
    )


def build_global_nuisance_base(
    data: pd.DataFrame, *, include_same_category: bool
) -> tuple[sparse.csr_matrix, dict[str, list[str]], dict[str, dict[str, int]], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Build one cohort-level sparse base and cache integer category codes once."""
    categorical = ["target_status", "physical_category_index", "block"]
    parts = [sparse.csr_matrix(np.ones((len(data), 1), dtype=np.float64))]
    levels_by_name: dict[str, list[str]] = {}
    column_maps: dict[str, dict[str, int]] = {}
    category_codes: dict[str, np.ndarray] = {}
    next_col = 1
    rows = np.arange(len(data), dtype=int)
    for name in categorical:
        # Convert to strings exactly once per family, never once per LOSO fold.
        values = data[name].astype(str)
        levels = sorted(values.unique().tolist())
        codes = pd.Categorical(values, categories=levels).codes.astype(np.int16)
        if (codes < 0).any():
            raise ValueError(f"Missing categorical nuisance level in {name}")
        part = sparse.csr_matrix(
            (np.ones(len(data), dtype=np.float64), (rows, codes)),
            shape=(len(data), len(levels)), dtype=np.float64,
        )
        parts.append(part)
        levels_by_name[name] = levels
        column_maps[name] = {level: next_col + i for i, level in enumerate(levels)}
        category_codes[name] = codes
        next_col += len(levels)
    base = sparse.hstack(parts, format="csr", dtype=np.float64)
    rt_values = pd.to_numeric(data["rt_s"], errors="coerce").to_numpy(float)
    if include_same_category:
        same_values = pd.to_numeric(
            data["same_category_as_previous"], errors="coerce"
        ).fillna(0).to_numpy(float)
    else:
        same_values = np.empty(0, dtype=float)
    return base, levels_by_name, column_maps, category_codes, rt_values, same_values


def materialize_fold_nuisance(context: dict, fold: dict) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Materialize only the active fold's exact train-coded nuisance matrices."""
    train_idx, test_idx = fold["train_idx"], fold["test_idx"]
    selected_cols = fold["selected_cols"]
    base = context["base"]
    Ntr_parts = [base[train_idx][:, selected_cols]]
    Nte_parts = [base[test_idx][:, selected_cols]]
    rt_median = fold["rt_median"]
    rt = context["rt_values"]
    Ntr_parts.append(sparse.csr_matrix(
        np.where(np.isfinite(rt[train_idx]), rt[train_idx], rt_median).reshape(-1, 1)
    ))
    Nte_parts.append(sparse.csr_matrix(
        np.where(np.isfinite(rt[test_idx]), rt[test_idx], rt_median).reshape(-1, 1)
    ))
    if context["include_same_category"]:
        same = context["same_values"]
        Ntr_parts.append(sparse.csr_matrix(same[train_idx].reshape(-1, 1)))
        Nte_parts.append(sparse.csr_matrix(same[test_idx].reshape(-1, 1)))
    return (
        sparse.hstack(Ntr_parts, format="csr", dtype=np.float64),
        sparse.hstack(Nte_parts, format="csr", dtype=np.float64),
    )


def build_family_context(
    data: pd.DataFrame, family: str, min_subjects: int
) -> dict:
    """Cache one cohort sparse base and compact fold statistics without pandas fold copies."""
    spec = FAMILIES[family]
    models = spec["models"]
    d = data.copy()
    d["_raw_index"] = d.index.to_numpy()
    d["target"] = d["target_status"].astype(str).eq("rare_target")
    d["y"] = pd.to_numeric(d["CzPz_mean_300_600_uV"], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["y", "physical_category_index"] + models).reset_index(drop=True)
    subject_values = d["subject"].astype(str).to_numpy()
    subjects = sorted(pd.unique(subject_values).tolist())
    if len(subjects) < min_subjects:
        raise ValueError(
            f"Only {len(subjects)} included subjects for {family}; minimum is {min_subjects}"
        )
    subject_codes = pd.Categorical(subject_values, categories=subjects).codes
    include_same = spec["include_same_category_nuisance"]
    base, levels_by_name, column_maps, category_codes, rt_values, same_values = (
        build_global_nuisance_base(d, include_same_category=include_same)
    )
    y_all = d["y"].to_numpy(float)
    target_all = d["target"].to_numpy(bool)
    folds = []
    print(
        f"NUISANCE_CONTEXT_START family={family} n={len(d)} base_shape={base.shape} "
        f"base_nnz={base.nnz} levels="
        f"{ {name: len(levels) for name, levels in levels_by_name.items()} }",
        flush=True,
    )
    for fold_idx, subject in enumerate(subjects):
        test_idx = np.flatnonzero(subject_codes == fold_idx)
        train_idx = np.flatnonzero(subject_codes != fold_idx)
        selected_cols = [0]
        columns = ["intercept"]
        for name in ["target_status", "physical_category_index", "block"]:
            present_codes = np.unique(category_codes[name][train_idx])
            for code in present_codes[1:]:
                level = levels_by_name[name][int(code)]
                selected_cols.append(column_maps[name][level])
                columns.append(f"{name}_{level}")
        # Preserve frozen column order: intercept, categorical dummies, RT, optional same-category.
        columns.append("rt_s")
        if include_same:
            columns.append("same_category_as_previous")
        rt_train = rt_values[train_idx]
        rt_median = float(np.nanmedian(rt_train)) if np.isfinite(rt_train).any() else 0.0
        temporary_fold = {
            "train_idx": train_idx, "test_idx": test_idx,
            "selected_cols": np.asarray(selected_cols, dtype=int),
            "rt_median": rt_median,
        }
        Ntr, _ = materialize_fold_nuisance({
            "base": base, "rt_values": rt_values,
            "same_values": same_values, "include_same_category": include_same,
        }, temporary_fold)
        folds.append({
            "subject": subject,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "selected_cols": temporary_fold["selected_cols"],
            "ytr": y_all[train_idx],
            "yte": y_all[test_idx],
            "target_tr": target_all[train_idx],
            "target_te": target_all[test_idx],
            "gram_inv": np.linalg.pinv((Ntr.T @ Ntr).toarray()),
            "Nty": np.asarray(Ntr.T @ y_all[train_idx]).ravel(),
            "rt_median": rt_median,
            "columns": columns,
        })
        del Ntr
        if fold_idx == 0 or (fold_idx + 1) % 25 == 0 or fold_idx + 1 == len(subjects):
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            print(
                f"NUISANCE_CONTEXT_PROGRESS family={family} fold={fold_idx+1}/{len(subjects)} "
                f"nuisance_p={len(selected_cols)+1+int(include_same)} "
                f"maxrss_mb={rss_mb:.1f}",
                flush=True,
            )
    return {
        "family": family,
        "models": models,
        "data": d,
        "row_indices": d["_raw_index"].to_numpy(int),
        "subjects": subjects,
        "folds": folds,
        "base": base,
        "rt_values": rt_values,
        "same_values": same_values,
        "include_same_category": include_same,
    }

def evaluate_family_fast(
    context: dict,
    X: np.ndarray,
    *,
    metric_names: tuple[str, ...] | list[str] | None = None,
    emit_diagnostics: bool = True,
) -> list[dict]:
    """Vectorized LOSO evaluation; optionally calculate only selected metrics."""
    models = context["models"]
    X = np.asarray(X, dtype=float)
    d = context["data"]
    if X.shape != (len(d), len(models)) or not np.isfinite(X).all():
        raise ValueError(
            f"Shifted predictor matrix has wrong shape or non-finite values: {X.shape}"
        )
    per_subject = []
    baseline_idx = models.index(FAMILIES[context["family"]]["baseline"])
    for fold in context["folds"]:
        Ntr, Nte = materialize_fold_nuisance(context, fold)
        ytr, yte = fold["ytr"], fold["yte"]
        target_tr, target_te = fold["target_tr"], fold["target_te"]
        Xtr = X[fold["train_idx"]]
        Xte = X[fold["test_idx"]]
        gram_inv = fold["gram_inv"]
        bx = gram_inv @ np.asarray(Ntr.T @ Xtr)
        xrtr = Xtr - np.asarray(Ntr @ bx)
        xrte = Xte - np.asarray(Nte @ bx)

        n_target = int(target_tr.sum())
        n_nontarget = int((~target_tr).sum())
        sd_target = (
            np.std(xrtr[target_tr], axis=0, ddof=1)
            if n_target > 1 else np.zeros(len(models))
        )
        sd_nontarget = (
            np.std(xrtr[~target_tr], axis=0, ddof=1)
            if n_nontarget > 1 else np.zeros(len(models))
        )
        valid = (sd_target >= 1e-8) & (sd_nontarget >= 1e-8)
        safe_t = np.where(sd_target < 1e-12, 1.0, sd_target)
        safe_n = np.where(sd_nontarget < 1e-12, 1.0, sd_nontarget)
        A = xrtr / safe_t[None, :] * target_tr[:, None]
        B = xrtr / safe_n[None, :] * (~target_tr)[:, None]
        Ate = xrte / safe_t[None, :] * target_te[:, None]
        Bte = xrte / safe_n[None, :] * (~target_te)[:, None]

        # Frisch-Waugh-Lovell reduction: eliminate the nuisance block first,
        # then solve only one 2x2 residualized system per candidate model.
        # This is algebraically equivalent to pinv([N,A,B]) but avoids
        # repeatedly pseudo-inverting (p+2)x(p+2) matrices 1.08M times.
        C = np.stack([A.T, B.T], axis=1)  # models x 2 x observations
        C = np.transpose(C, (0, 2, 1))    # models x observations x 2
        Cte = np.stack([Ate.T, Bte.T], axis=1)
        Cte = np.transpose(Cte, (0, 2, 1))
        # Project candidate columns off the nuisance space using only the
        # small p-by-p Gram inverse. Never materialize/store pinv(Ntr), whose
        # dimensions are nuisance_columns x training_trials for every fold.
        # Sparse nuisance products are evaluated for the two predictor
        # channels separately, avoiding a dense trials-by-nuisance expansion.
        NtrC = np.stack(
            [np.asarray(Ntr.T @ C[:, :, k].T) for k in range(2)], axis=2
        ).transpose(1, 0, 2)
        nuisance_C = np.einsum("pq,mqk->mpk", gram_inv, NtrC)
        Ntr_nuisance_C = np.stack(
            [np.asarray(Ntr @ nuisance_C[:, :, k].T) for k in range(2)], axis=2
        ).transpose(1, 0, 2)
        C_res = C - Ntr_nuisance_C
        y_res = ytr - np.asarray(Ntr @ (gram_inv @ fold["Nty"])).ravel()
        gram2 = np.einsum("mnk,mnl->mkl", C_res, C_res)
        rhs2 = np.einsum("mnk,n->mk", C_res, y_res)
        gamma = np.einsum("mkl,ml->mk", np.linalg.pinv(gram2), rhs2)
        Cgamma = np.einsum("mnk,mk->mn", C, gamma)
        Ntr_Cgamma = np.asarray(Ntr.T @ Cgamma.T).T
        nuisance_rhs = fold["Nty"][None, :] - Ntr_Cgamma
        beta_nuisance = np.einsum("pq,mq->mp", gram_inv, nuisance_rhs)
        pred = np.asarray(Nte @ beta_nuisance.T) + np.einsum("mnk,mk->nm", Cte, gamma)
        pred[:, ~valid] = np.nan
        if not valid[baseline_idx]:
            raise ValueError(
                f"Frozen baseline {models[baseline_idx]} is not identifiable "
                f"in {context['family']} fold {fold['subject']}"
            )
        null_pred = np.asarray(Nte @ (gram_inv @ fold["Nty"])).ravel()
        row = {"subject": fold["subject"], "predictions": pred,
               "observed": yte, "target": target_te, "null_prediction": null_pred}
        per_subject.append(row)

    selected_metrics = list(METRICS if metric_names is None else metric_names)
    unknown_metrics = sorted(set(selected_metrics) - set(METRICS))
    if unknown_metrics:
        raise ValueError(f"Unknown metric selection: {unknown_metrics}")
    values_by_model = {name: {metric: [] for metric in selected_metrics} for name in models}
    for fold in per_subject:
        y = fold["observed"]
        target = fold["target"]
        non = ~target
        baseline_pred = fold["predictions"][:, baseline_idx]
        null_pred = fold["null_prediction"]
        if emit_diagnostics and any(fold is item for item in per_subject[:3]):
            print("BASELINE_FOLD_DIAGNOSTIC " + json.dumps({
                "family": context["family"],
                "subject": str(fold["subject"]),
                "y_shape": list(np.shape(y)),
                "target_dtype": str(np.asarray(target).dtype),
                "target_n": int(np.asarray(target, dtype=bool).sum()),
                "nontarget_n": int(np.asarray(non, dtype=bool).sum()),
                "y_finite_n": int(np.isfinite(y).sum()),
                "baseline_prediction_finite_n": int(np.isfinite(baseline_pred).sum()),
                "baseline_prediction_n": int(len(baseline_pred)),
                "baseline_mse_nontarget": metric(y, baseline_pred, non),
                "baseline_mse_all": metric(y, baseline_pred),
            }, ensure_ascii=False), flush=True)
        for mi, model in enumerate(models):
            pred = fold["predictions"][:, mi]
            if not np.isfinite(pred).all():
                continue
            paired_values = {}
            if "delta_vs_baseline_all" in selected_metrics:
                paired_values["delta_vs_baseline_all"] = finite_metric_difference(
                    y, baseline_pred, pred
                )
            if "delta_vs_baseline_target" in selected_metrics:
                paired_values["delta_vs_baseline_target"] = finite_metric_difference(
                    y, baseline_pred, pred, target
                )
            if "delta_vs_baseline_nontarget" in selected_metrics:
                paired_values["delta_vs_baseline_nontarget"] = finite_metric_difference(
                    y, baseline_pred, pred, non
                )
            if "improvement_vs_null_all" in selected_metrics:
                paired_values["improvement_vs_null_all"] = finite_metric_difference(
                    y, null_pred, pred
                )
            # A fold with no held-out observations in a subgroup has no defined
            # subgroup MSE. Exclude that fold for this metric only; never encode
            # an undefined value as zero or let NaN poison the cohort mean.
            for metric_name, value in paired_values.items():
                if value is not None:
                    values_by_model[model][metric_name].append(value)
    if emit_diagnostics:
        print("BASELINE_METRIC_AGGREGATE " + json.dumps({
        "family": context["family"],
        "baseline": FAMILIES[context["family"]]["baseline"],
        "metric_lengths": {name: len(values_by_model[FAMILIES[context["family"]]["baseline"]][name]) for name in selected_metrics},
        "metric_finite": {name: int(np.isfinite(np.asarray(values_by_model[FAMILIES[context["family"]]["baseline"]][name], dtype=float)).sum()) for name in selected_metrics},
        "metric_nan": {name: int(np.isnan(np.asarray(values_by_model[FAMILIES[context["family"]]["baseline"]][name], dtype=float)).sum()) for name in selected_metrics},
        "metric_samples": {name: [float(x) for x in values_by_model[FAMILIES[context["family"]]["baseline"]][name][:3]] for name in selected_metrics},
    }, ensure_ascii=False), flush=True)
    rows = []
    for model in models:
        row = {
            "model_family": context["family"],
            "model": model,
            "n_subjects_included": len(context["subjects"]),
        }
        for name in selected_metrics:
            vals = np.asarray(values_by_model[model][name], dtype=float)
            row[name] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"n_subjects_{name}"] = int(len(vals))
        rows.append(row)
    return rows

def verify_checkpoint_compatibility(
    raw: pd.DataFrame,
    contexts: dict[str, dict],
    block_shift_plan: list[tuple[str, int, np.ndarray]],
    checkpoint: dict,
    *,
    seed: int,
    through_iteration: int,
    n_probes: int = 5,
) -> list[int]:
    """Numerically verify a checkpoint when an order-sensitive raw hash differs."""
    if through_iteration < 1:
        raise ValueError("Checkpoint has no completed replicates to verify")
    probes = sorted(set(
        np.linspace(1, through_iteration, num=min(n_probes, through_iteration), dtype=int).tolist()
    ))
    saved_audit = {
        int(row["iteration"]): row for row in checkpoint.get("offset_audit", [])
    }
    saved_rows = pd.DataFrame(checkpoint.get("simulation_rows", []))
    if saved_rows.empty:
        raise ValueError("Checkpoint has no simulation records for compatibility probes")
    probe_rng = np.random.default_rng(seed)
    probe_set = set(probes)
    for iteration in range(1, through_iteration + 1):
        shifted_values, offsets = shift_predictor_matrix(raw, probe_rng, block_shift_plan)
        if iteration not in probe_set:
            continue
        audit = saved_audit.get(iteration)
        if audit is None:
            raise ValueError(f"Checkpoint is missing offset audit for probe replicate {iteration}")
        offsets_sha256 = hashlib.sha256(
            json.dumps(offsets, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if offsets_sha256 != audit.get("offsets_sha256"):
            raise ValueError(
                f"Checkpoint offset sequence differs at probe replicate {iteration}"
            )
        current_rows = []
        for family, context in contexts.items():
            model_positions = [PREDICTORS.index(name) for name in context["models"]]
            selected_positions = raw.index.get_indexer(context["row_indices"])
            X_shifted = shifted_values[np.ix_(selected_positions, model_positions)]
            current_rows.extend(evaluate_family_fast(context, X_shifted))
        expected = saved_rows[saved_rows["iteration"].eq(iteration)]
        if len(expected) != len(current_rows):
            raise ValueError(
                f"Checkpoint model record count differs at probe replicate {iteration}"
            )
        expected_by_key = {
            (str(row["model_family"]), str(row["model"])): row
            for row in expected.to_dict(orient="records")
        }
        for current in current_rows:
            key = (str(current["model_family"]), str(current["model"]))
            saved = expected_by_key.get(key)
            if saved is None:
                raise ValueError(
                    f"Checkpoint is missing model {key} at probe replicate {iteration}"
                )
            for field in [
                "n_subjects_included", *METRICS,
                *(f"n_subjects_{name}" for name in METRICS),
            ]:
                a, b = current[field], saved[field]
                # Older checkpoints stored NaN-poisoned fold means and counted
                # undefined empty-mask folds as subjects. Permit only this known
                # nontarget-metric migration here; the full replay below verifies
                # offsets and all unaffected metrics before repairing those fields.
                if (
                    field == "delta_vs_baseline_nontarget"
                    and not np.isfinite(float(b)) and np.isfinite(float(a))
                ):
                    continue
                if (
                    field == "n_subjects_delta_vs_baseline_nontarget"
                    and isinstance(a, (int, np.integer))
                    and isinstance(b, (int, np.integer))
                    and int(b) >= int(a)
                ):
                    # Legacy checkpoints counted empty-mask NaN folds as subjects.
                    # The complete replay below verifies and repairs this count.
                    continue
                if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
                    matched = int(a) == int(b)
                else:
                    # Recomputed floating-point model predictions can differ
                    # at sub-nanoscopic absolute scale across identical CPU runs.
                    # Keep relative tolerance strict and allow only 2e-10 absolute drift.
                    matched = bool(np.isclose(
                        float(a), float(b), rtol=1e-8, atol=2e-10, equal_nan=True
                    ))
                if not matched:
                    raise ValueError(
                        f"Checkpoint numerical parity failed at replicate {iteration}, "
                        f"model {key}, field {field}: current={a!r}, saved={b!r}"
                    )
    print(
        "CHECKPOINT_COMPATIBILITY_PROBE_PASS "
        f"replicates={probes} models_per_replicate={sum(len(c['models']) for c in contexts.values())}",
        flush=True,
    )
    return probes


def run_simulation(
    raw: pd.DataFrame, *, reps: int, seed: int, min_subjects: int,
    output_dir: Path,
) -> dict:
    if reps != 2000 and min_subjects >= 10:
        raise ValueError("The full-cohort formal run is locked to exactly 2,000 replicates")
    raw = raw.copy()
    raw["block"] = pd.to_numeric(
        raw["candidate_block_index_from_digit1_runs"], errors="raise"
    ).astype(int)
    raw["trial"] = pd.to_numeric(
        raw["candidate_task_trial_index"], errors="raise"
    ).astype(int)
    validate_complete_blocks(raw)
    # Block order is invariant across all replicates; cache it once rather than
    # repeating 1,350 pandas group/sort operations in every replicate.
    block_shift_plan = build_block_shift_plan(raw)
    inclusion_before = parse_bool_series(raw["included_primary"]).to_numpy()
    included_n = int(inclusion_before.sum())
    rng = np.random.default_rng(seed)

    # Construct the fixed outcome/nuisance fold contexts once. Candidate predictor
    # values are always taken from the post-shift, post-inclusion table below.
    observed_input = raw[
        parse_bool_series(raw["included_primary"])
    ].copy()
    observed_input["physical_category_index"] = pd.to_numeric(
        observed_input["physical_category_index"], errors="coerce"
    )
    observed_input = observed_input[
        observed_input["physical_category_index"].notna()
    ].copy()
    contexts = {
        family: build_family_context(observed_input, family, min_subjects)
        for family in FAMILIES
    }
    observed_rows = []
    for family, context in contexts.items():
        X_observed = raw.loc[context["row_indices"], context["models"]].to_numpy(float)
        observed_rows.extend(evaluate_family_fast(context, X_observed))
    observed = pd.DataFrame(observed_rows)

    simulation_rows = []
    offset_audit = []
    offset_rows = []
    offset_chunk_files = []
    checkpoint_path = output_dir / ".pursue_circular_shift_checkpoint.pkl"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_columns = [
        "subject", "candidate_block_index_from_digit1_runs",
        "candidate_task_trial_index", "included_primary",
        "CzPz_mean_300_600_uV", *PREDICTORS,
    ]
    raw_fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(raw[checkpoint_columns], index=True).values.tobytes()
    ).hexdigest()
    start_iteration = 1
    fingerprint_verified = False
    if checkpoint_path.exists():
        with checkpoint_path.open("rb") as handle:
            checkpoint = pickle.load(handle)
        if checkpoint.get("seed") != seed or checkpoint.get("reps") != reps:
            raise ValueError("Checkpoint seed/reps do not match this formal run")
        if (checkpoint.get("raw_rows") != len(raw)
                or checkpoint.get("raw_subjects") != int(raw.subject.nunique())):
            raise ValueError(
                "Checkpoint cohort dimensions do not match current input: "
                f"saved_rows={checkpoint.get('raw_rows')} current_rows={len(raw)} "
                f"saved_subjects={checkpoint.get('raw_subjects')} "
                f"current_subjects={int(raw.subject.nunique())}"
            )
        fingerprint_verified = False
        if checkpoint.get("raw_fingerprint") != raw_fingerprint:
            verify_checkpoint_compatibility(
                raw, contexts, block_shift_plan, checkpoint,
                seed=seed, through_iteration=int(checkpoint["next_iteration"]) - 1,
            )
            fingerprint_verified = True
        simulation_rows = checkpoint["simulation_rows"]
        offset_audit = checkpoint["offset_audit"]
        offset_chunk_files = checkpoint.get("offset_chunk_files", [])
        rng.bit_generator.state = checkpoint["rng_state"]
        start_iteration = int(checkpoint["next_iteration"])
        print(f"Resuming at replicate {start_iteration}/{reps}", flush=True)

    def flush_offset_chunk() -> None:
        if not offset_rows:
            return
        chunk_name = f"pursue_circular_shift_block_offsets_part_{len(offset_chunk_files)+1:04d}.tsv.gz"
        pd.DataFrame(offset_rows).to_csv(
            output_dir / chunk_name, sep="\t", index=False, compression="gzip"
        )
        offset_chunk_files.append(chunk_name)
        offset_rows.clear()

    def save_checkpoint(
        next_iteration: int,
        *,
        nontarget_repair_next_iteration: int | None = None,
        nontarget_repair_rng_state: dict | None = None,
    ) -> None:
        flush_offset_chunk()
        payload = {
            "seed": seed, "reps": reps, "raw_rows": len(raw),
            "raw_subjects": int(raw.subject.nunique()),
            "raw_fingerprint": raw_fingerprint,
            "next_iteration": next_iteration,
            "rng_state": rng.bit_generator.state,
            "simulation_rows": simulation_rows,
            "offset_audit": offset_audit,
            "offset_chunk_files": offset_chunk_files,
        }
        if nontarget_repair_next_iteration is not None:
            payload["nontarget_repair_next_iteration"] = nontarget_repair_next_iteration
            payload["nontarget_repair_rng_state"] = nontarget_repair_rng_state
        temporary = checkpoint_path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            import os
            os.fsync(handle.fileno())
        temporary.replace(checkpoint_path)

    # Migrate legacy checkpoints whose nontarget fold means were poisoned by
    # empty held-out masks. Replay the exact seeded offsets and update only the
    # affected metric/count fields; all other saved replicate metrics remain
    # byte-for-byte represented by their original values.
    needs_nontarget_repair = any(
        not np.isfinite(float(row.get("delta_vs_baseline_nontarget", np.nan)))
        for row in simulation_rows
    )
    if needs_nontarget_repair:
        completed = start_iteration - 1
        print(
            f"CHECKPOINT_NONTARGET_REPAIR_START completed_replicates={completed}",
            flush=True,
        )
        saved_audit = {
            int(row["iteration"]): row for row in offset_audit
        }
        saved_by_key = {
            (int(row["iteration"]), str(row["model_family"]), str(row["model"])): row
            for row in simulation_rows
        }
        repair_start = int(checkpoint.get("nontarget_repair_next_iteration", 1))
        if repair_start < 1 or repair_start > completed + 1:
            raise ValueError(
                f"Invalid checkpoint nontarget repair cursor: {repair_start}"
            )
        replay_rng = np.random.default_rng(seed)
        if repair_start > 1:
            repair_rng_state = checkpoint.get("nontarget_repair_rng_state")
            if repair_rng_state is None:
                raise ValueError(
                    "Checkpoint has a repair cursor but no repair RNG state"
                )
            replay_rng.bit_generator.state = repair_rng_state
        repaired_records = 0
        print(
            f"CHECKPOINT_NONTARGET_REPAIR_RESUME next={repair_start}/{completed}",
            flush=True,
        )
        for iteration in range(repair_start, completed + 1):
            shifted_values, offsets = shift_predictor_matrix(
                raw, replay_rng, block_shift_plan
            )
            audit = saved_audit.get(iteration)
            if audit is None:
                raise ValueError(
                    f"Checkpoint missing offset audit during nontarget repair at {iteration}"
                )
            offsets_sha256 = hashlib.sha256(
                json.dumps(offsets, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if offsets_sha256 != audit.get("offsets_sha256"):
                raise ValueError(
                    f"Checkpoint offset sequence differs during nontarget repair "
                    f"at replicate {iteration}"
                )
            for family, context in contexts.items():
                model_positions = [PREDICTORS.index(name) for name in context["models"]]
                selected_positions = raw.index.get_indexer(context["row_indices"])
                X_shifted = shifted_values[np.ix_(selected_positions, model_positions)]
                replay_rows = evaluate_family_fast(
                    context, X_shifted,
                    metric_names=("delta_vs_baseline_nontarget",),
                    emit_diagnostics=False,
                )
                for current in replay_rows:
                    key = (iteration, str(current["model_family"]), str(current["model"]))
                    saved = saved_by_key.get(key)
                    if saved is None:
                        raise ValueError(
                            f"Checkpoint missing model record during repair: {key}"
                        )
                    repaired_value = float(current["delta_vs_baseline_nontarget"])
                    if not np.isfinite(repaired_value):
                        raise ValueError(
                            f"Recomputed non-target metric is non-finite at {key}"
                        )
                    saved["delta_vs_baseline_nontarget"] = repaired_value
                    saved["n_subjects_delta_vs_baseline_nontarget"] = current[
                        "n_subjects_delta_vs_baseline_nontarget"
                    ]
                    repaired_records += 1
            if iteration % 25 == 0 or iteration == completed:
                save_checkpoint(
                    start_iteration,
                    nontarget_repair_next_iteration=iteration + 1,
                    nontarget_repair_rng_state=replay_rng.bit_generator.state,
                )
                print(
                    f"CHECKPOINT_NONTARGET_REPAIR_PROGRESS {iteration}/{completed} "
                    f"repaired_records={repaired_records}",
                    flush=True,
                )
        if any(
            not np.isfinite(float(row["delta_vs_baseline_nontarget"]))
            for row in simulation_rows
        ):
            raise ValueError(
                "Nontarget metric repair left non-finite checkpoint records"
            )
        print(
            f"CHECKPOINT_NONTARGET_REPAIR_PASS repaired_records={repaired_records} "
            f"replicates={completed}",
            flush=True,
        )
        save_checkpoint(start_iteration)

    if fingerprint_verified:
        # Promote the verified current fingerprint immediately, so later
        # resumptions can use the inexpensive exact-hash path.
        save_checkpoint(start_iteration)

    for iteration in range(start_iteration, reps + 1):
        shifted_values, offsets = shift_predictor_matrix(raw, rng, block_shift_plan)
        # Critical ordering is unchanged: values are rotated on every complete
        # original block before selecting the frozen included_primary/category-valid
        # rows. Context row indices encode exactly those frozen post-shift filters;
        # outcomes, identities, nuisance columns and inclusion flags never move.
        for family, context in contexts.items():
            model_positions = [PREDICTORS.index(name) for name in context["models"]]
            selected_positions = raw.index.get_indexer(context["row_indices"])
            X_shifted = shifted_values[np.ix_(selected_positions, model_positions)]
            rows = evaluate_family_fast(context, X_shifted)
            for row in rows:
                row["iteration"] = iteration
                simulation_rows.append(row)
        offsets_array = np.array([x["offset_trials"] for x in offsets], dtype=int)
        offset_rows.extend({"iteration": iteration, **entry} for entry in offsets)
        offset_audit.append({
            "iteration": iteration,
            "n_subject_blocks": len(offsets),
            "offset_min": int(offsets_array.min()),
            "offset_max": int(offsets_array.max()),
            "n_distinct_offsets": int(np.unique(offsets_array).size),
            "offsets_sha256": hashlib.sha256(
                json.dumps(offsets, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        })
        if iteration % 25 == 0 or iteration == reps:
            print(f"Completed circular-shift replicate {iteration}/{reps}", flush=True)
        if iteration % 25 == 0:
            save_checkpoint(iteration + 1)

    flush_offset_chunk()
    sims = pd.DataFrame(simulation_rows)
    expected_records = reps * sum(len(v["models"]) for v in FAMILIES.values())
    if len(sims) != expected_records:
        raise AssertionError(
            f"Simulation record count mismatch: {len(sims)} != {expected_records}"
        )
    if sims["iteration"].nunique() != reps:
        raise AssertionError("Missing or duplicated simulation iterations")
    if sims.duplicated(["iteration", "model_family", "model"]).any():
        raise AssertionError("Duplicate iteration/family/model records")

    summary_rows = []
    for _, obs in observed.iterrows():
        subset = sims[
            sims["model_family"].eq(obs["model_family"])
            & sims["model"].eq(obs["model"])
        ]
        for metric_name in METRICS:
            null = pd.to_numeric(subset[metric_name], errors="coerce").dropna().to_numpy(float)
            observed_value = float(obs[metric_name])
            if not len(null) or not np.isfinite(observed_value):
                family_context = contexts[str(obs["model_family"])]
                target_values = family_context["data"]["target"].to_numpy(bool)
                diagnostic = {
                    "family": str(obs["model_family"]),
                    "model": str(obs["model"]),
                    "metric": metric_name,
                    "observed_value": observed_value,
                    "null_finite_n": int(len(null)),
                    "null_rows": int(len(subset)),
                    "null_nan_n": int(pd.to_numeric(subset[metric_name], errors="coerce").isna().sum()),
                    "observed_n_subjects": int(obs.get(f"n_subjects_{metric_name}", -1)),
                    "n_context_rows": int(len(target_values)),
                    "n_target_rows": int(target_values.sum()),
                    "n_nontarget_rows": int((~target_values).sum()),
                    "target_status_counts": family_context["data"]["target_status"].astype(str).value_counts().to_dict(),
                }
                print("NULL_SUMMARY_DIAGNOSTIC " + json.dumps(diagnostic, ensure_ascii=False), flush=True)
                raise ValueError(
                    f"Cannot summarize null distribution for {obs['model_family']}/"
                    f"{obs['model']}/{metric_name}; diagnostic={json.dumps(diagnostic, ensure_ascii=False)}"
                )
            summary_rows.append({
                "model_family": obs["model_family"],
                "model": obs["model"],
                "metric": metric_name,
                "observed": observed_value,
                "null_mean": float(np.mean(null)),
                "null_sd": float(np.std(null, ddof=1)),
                "null_q025": float(np.quantile(null, 0.025)),
                "null_median": float(np.quantile(null, 0.5)),
                "null_q975": float(np.quantile(null, 0.975)),
                "empirical_two_sided_p": float(
                    (1 + np.sum(np.abs(null) >= abs(observed_value))) / (len(null) + 1)
                ),
                "valid_null_replicates": int(len(null)),
                "formal_replicates": reps,
                "seed": seed,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    sims.to_csv(output_dir / "pursue_circular_shift_iteration_records.tsv.gz",
                sep="\t", index=False, compression="gzip")
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "pursue_circular_shift_null_summary.tsv", sep="\t", index=False
    )
    pd.DataFrame(offset_audit).to_csv(
        output_dir / "pursue_circular_shift_offset_audit.tsv", sep="\t", index=False
    )
    block_offset_path = output_dir / "pursue_circular_shift_block_offsets.tsv.gz"
    if block_offset_path.exists():
        block_offset_path.unlink()
    first_chunk = True
    for chunk_name in offset_chunk_files:
        chunk_path = output_dir / chunk_name
        for frame in pd.read_csv(chunk_path, sep="\t", chunksize=100000):
            frame.to_csv(
                block_offset_path, sep="\t", index=False,
                mode="w" if first_chunk else "a", header=first_chunk,
                compression="gzip",
            )
            first_chunk = False
        chunk_path.unlink()
    if first_chunk:
        raise AssertionError("No block-offset audit chunks were written")
    observed.to_csv(output_dir / "pursue_circular_shift_observed_loso.tsv",
                    sep="\t", index=False)
    report = {
        "status": "PASS",
        "dataset": "PURSUE ds007056 / on007056",
        "simulation": "within-subject, within-original-40-trial-block circular shift of all frozen candidate predictor columns jointly",
        "formal_replicates": reps,
        "seed": seed,
        "offset_rule": "one independent integer offset 1..39 per subject x original block x replicate; zero/identity shift excluded",
        "preserved": [
            "40 original trial rows and order per subject x block before rotation",
            "subject and block boundaries",
            "joint cross-predictor alignment and each predictor's circular sequence",
            "frozen included_primary flags and EEG outcomes",
        ],
        "filter_order": "candidate predictor rotation on complete raw 40-trial blocks first; included_primary filtering and physical_category_index non-missing restriction second",
        "loso": "frozen nuisance and model fit expressed through algebraically equivalent training-fold sufficient statistics; verified against fit_fold; all nuisance and candidate coefficients use outer-training participants only",
        "n_raw_subjects": int(raw["subject"].nunique()),
        "n_raw_trials": int(len(raw)),
        "n_raw_blocks": int(raw.groupby(["subject", "candidate_block_index_from_digit1_runs"]).ngroups),
        "n_included_primary_trials": included_n,
        "n_included_primary_subjects": int(raw.loc[inclusion_before, "subject"].nunique()),
        "candidate_predictors": PREDICTORS,
        "families": {k: {"models": v["models"], "baseline": v["baseline"]} for k, v in FAMILIES.items()},
        "iteration_records": len(sims),
        "expected_iteration_records": expected_records,
        "offset_audit_records": len(offset_audit),
        "block_offset_records": reps * len(block_shift_plan),
        "files": [
            "pursue_circular_shift_iteration_records.tsv.gz",
            "pursue_circular_shift_null_summary.tsv",
            "pursue_circular_shift_offset_audit.tsv",
            "pursue_circular_shift_block_offsets.tsv.gz",
            "pursue_circular_shift_observed_loso.tsv",
        ],
        "interpretation_caution": "Pre-ICA exploratory inference only; no winning model or confirmed neural mechanism is declared.",
    }
    (output_dir / "pursue_circular_shift_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--allow-small-cohort", action="store_true")
    args = parser.parse_args()
    raw = pd.read_csv(args.results_dir / "pursue_trial_level_eeg.tsv.gz", sep="\t")
    report = run_simulation(
        raw,
        reps=args.reps,
        seed=args.seed,
        min_subjects=2 if args.allow_small_cohort else 10,
        output_dir=args.output_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
