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
from pathlib import Path

import numpy as np
import pandas as pd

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


def circular_shift_predictors(
    raw: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    """Jointly rotate all candidate columns within each original 40-trial block."""
    validate_complete_blocks(raw)
    shifted = raw.copy(deep=True)
    offsets: list[dict] = []
    group_cols = ["subject", "candidate_block_index_from_digit1_runs"]
    for (subject, block), index in shifted.groupby(group_cols, sort=True).groups.items():
        ordered = shifted.loc[index].sort_values(
            "candidate_task_trial_index", kind="stable"
        ).index
        offset = int(rng.integers(1, 40))  # exclude identity; offsets 1..39
        values = shifted.loc[ordered, PREDICTORS].to_numpy(dtype=float)
        shifted.loc[ordered, PREDICTORS] = np.roll(values, shift=offset, axis=0)
        offsets.append({
            "subject": str(subject),
            "block": int(block),
            "offset_trials": offset,
        })
    # Explicitly prove that the operation did not alter trial identities or flags.
    identity = ["subject", "candidate_block_index_from_digit1_runs",
                "candidate_task_trial_index", "included_primary"]
    if not shifted[identity].equals(raw[identity]):
        raise AssertionError("Circular shifting changed trial identity or inclusion flags")
    return shifted, offsets


def build_family_context(
    data: pd.DataFrame, family: str, min_subjects: int
) -> dict:
    """Precompute fold-specific nuisance sufficient statistics once.

    Candidate predictors are the only quantities randomized. The nuisance
    design and EEG outcome are fixed across all circular-shift replicates.
    Training-fold design matrices are checked against make_pursue_nuisance
    for every held-out subject before the fast sufficient-statistics path runs.
    """
    spec = FAMILIES[family]
    models = spec["models"]
    d = data.copy()
    d["_raw_index"] = d.index.to_numpy()
    d["target"] = d["target_status"].astype(str).eq("rare_target")
    d["y"] = pd.to_numeric(d["CzPz_mean_300_600_uV"], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["y", "physical_category_index"] + models).reset_index(drop=True)
    subjects = sorted(d["subject"].astype(str).unique())
    if len(subjects) < min_subjects:
        raise ValueError(
            f"Only {len(subjects)} included subjects for {family}; minimum is {min_subjects}"
        )
    rt = pd.to_numeric(d["rt_s"], errors="coerce")
    if rt.isna().any():
        raise ValueError(
            "included_primary rows contain missing RT; exact training-fold median "
            "imputation cannot be represented by one shared nuisance design"
        )

    categorical = ["target_status", "physical_category_index", "block"]
    x_nuisance = pd.get_dummies(
        d[categorical].astype(str), columns=categorical, drop_first=True, dtype=float
    )
    x_nuisance["rt_s"] = rt.to_numpy(float)
    if spec["include_same_category_nuisance"]:
        x_nuisance["same_category_as_previous"] = pd.to_numeric(
            d["same_category_as_previous"], errors="coerce"
        ).fillna(0).to_numpy(float)
    x_nuisance.insert(0, "intercept", 1.0)
    columns = list(x_nuisance.columns)
    N = x_nuisance.to_numpy(float)
    y = d["y"].to_numpy(float)
    target = d["target"].to_numpy(bool)
    n_rows, p = N.shape
    subject_indices = [
        np.flatnonzero(d["subject"].astype(str).eq(subject).to_numpy())
        for subject in subjects
    ]

    # Verify exact equivalence to the frozen train-only dummy/RT nuisance builder.
    for subject, test_idx in zip(subjects, subject_indices):
        train_mask = ~d["subject"].astype(str).eq(subject).to_numpy()
        test_mask = ~train_mask
        xtr, xte, _, fold_columns = make_pursue_nuisance(
            d.loc[train_mask], d.loc[test_mask],
            include_same_category=spec["include_same_category_nuisance"],
        )
        if fold_columns != columns:
            raise ValueError(
                f"Nuisance factor levels differ in LOSO fold {subject}; "
                "cannot use the cached exact-design simulation path"
            )
        if not np.allclose(xtr, N[train_mask], rtol=0, atol=1e-12):
            raise ValueError(f"Cached training nuisance design differs in fold {subject}")
        if not np.allclose(xte, N[test_mask], rtol=0, atol=1e-12):
            raise ValueError(f"Cached held-out nuisance design differs in fold {subject}")

    group_masks = [target, ~target]
    SNN_total = N.T @ N
    SNy_total = N.T @ y
    static_group_total = []
    subject_static = []
    for group_mask in group_masks:
        Ng = N[group_mask]
        yg = y[group_mask]
        static_group_total.append({
            "SNN": Ng.T @ Ng,
            "sumN": Ng.sum(axis=0),
            "n": int(group_mask.sum()),
            "SNy": Ng.T @ yg,
        })

    for idx in subject_indices:
        Ns = N[idx]
        ys = y[idx]
        ts = target[idx]
        item = {"SNN": Ns.T @ Ns, "SNy": Ns.T @ ys, "groups": []}
        for local_mask in [ts, ~ts]:
            Nsg = Ns[local_mask]
            ysg = ys[local_mask]
            item["groups"].append({
                "SNN": Nsg.T @ Nsg,
                "sumN": Nsg.sum(axis=0),
                "n": int(local_mask.sum()),
                "SNy": Nsg.T @ ysg,
            })
        subject_static.append(item)

    folds = []
    for subject, idx, own in zip(subjects, subject_indices, subject_static):
        SNN_train = SNN_total - own["SNN"]
        SNy_train = SNy_total - own["SNy"]
        pinv_SNN = np.linalg.pinv(SNN_train)
        fold = {
            "subject": subject,
            "test_idx": idx,
            "Nte": N[idx],
            "yte": y[idx],
            "target_te": target[idx],
            "SNN": SNN_train,
            "SNy": SNy_train,
            "pinv_SNN": pinv_SNN,
            "beta_null": pinv_SNN @ SNy_train,
            "groups": [],
        }
        for g in range(2):
            fold["groups"].append({
                "SNN": static_group_total[g]["SNN"] - own["groups"][g]["SNN"],
                "sumN": static_group_total[g]["sumN"] - own["groups"][g]["sumN"],
                "n": static_group_total[g]["n"] - own["groups"][g]["n"],
                "SNy": static_group_total[g]["SNy"] - own["groups"][g]["SNy"],
            })
        folds.append(fold)

    return {
        "family": family,
        "models": models,
        "columns": columns,
        "data": d,
        "row_indices": d["_raw_index"].to_numpy(int),
        "N": N,
        "y": y,
        "target": target,
        "subjects": subjects,
        "subject_indices": subject_indices,
        "folds": folds,
        "n_rows": n_rows,
        "nuisance_columns": p,
    }


def evaluate_family_fast(context: dict, X: np.ndarray) -> list[dict]:
    """Evaluate every LOSO fold from exact small sufficient-statistic systems."""
    models = context["models"]
    n_subjects = len(context["subjects"])
    n_models = len(models)
    p = context["nuisance_columns"]
    N, y, target = context["N"], context["y"], context["target"]
    X = np.asarray(X, dtype=float)
    if X.shape != (len(y), n_models) or not np.isfinite(X).all():
        raise ValueError(
            f"Shifted predictor matrix has wrong shape or non-finite values: {X.shape}"
        )

    # Predictor cross-products are accumulated by subject and target condition.
    # A LOSO training set is total minus the held-out participant.
    subj_stats = []
    for idx in context["subject_indices"]:
        item = {"groups": []}
        for group_mask in [target[idx], ~target[idx]]:
            rows = idx[group_mask]
            Ng, Xg, yg = N[rows], X[rows], y[rows]
            item["groups"].append({
                "SNX": Ng.T @ Xg,
                "sumX": Xg.sum(axis=0),
                "sumX2": np.square(Xg).sum(axis=0),
                "sumXY": (Xg * yg[:, None]).sum(axis=0),
            })
        subj_stats.append(item)

    total_groups = []
    for g in range(2):
        total_groups.append({
            key: np.sum([s["groups"][g][key] for s in subj_stats], axis=0)
            for key in ("SNX", "sumX", "sumX2", "sumXY")
        })

    per_subject = np.full((n_subjects, n_models, 4), np.nan, dtype=float)
    baseline_idx = models.index(FAMILIES[context["family"]]["baseline"])

    for si, (fold, own) in enumerate(zip(context["folds"], subj_stats)):
        train_groups = []
        for g in range(2):
            train_groups.append({
                key: total_groups[g][key] - own["groups"][g][key]
                for key in ("SNX", "sumX", "sumX2", "sumXY")
            })

        SNX_train = train_groups[0]["SNX"] + train_groups[1]["SNX"]
        bx = fold["pinv_SNN"] @ SNX_train
        sd_values, SNA_values, AA_values, Ay_values = [], [], [], []
        for g in range(2):
            stats = train_groups[g]
            static = fold["groups"][g]
            n_g = static["n"]
            if n_g <= 1:
                sd = np.zeros(n_models)
                sum_xres2 = np.zeros(n_models)
                SNA = np.zeros((p, n_models))
                AA = np.zeros(n_models)
                Ay = np.zeros(n_models)
            else:
                sum_xres = stats["sumX"] - static["sumN"] @ bx
                sum_xres2 = (
                    stats["sumX2"]
                    - 2.0 * np.einsum("pm,pm->m", bx, stats["SNX"])
                    + np.einsum("pm,pq,qm->m", bx, static["SNN"], bx)
                )
                variance = (
                    sum_xres2 - np.square(sum_xres) / n_g
                ) / (n_g - 1)
                sd = np.sqrt(np.maximum(variance, 0.0))
                safe_sd = np.where(sd < 1e-12, 1.0, sd)
                SNA = (
                    stats["SNX"] - static["SNN"] @ bx
                ) / safe_sd[None, :]
                AA = sum_xres2 / np.square(safe_sd)
                Ay = (
                    stats["sumXY"] - np.einsum("pm,p->m", bx, static["SNy"])
                ) / safe_sd
            sd_values.append(sd)
            SNA_values.append(SNA)
            AA_values.append(AA)
            Ay_values.append(Ay)

        sd_t, sd_n = sd_values
        valid = (sd_t >= 1e-8) & (sd_n >= 1e-8)
        G = np.zeros((n_models, p + 2, p + 2), dtype=float)
        G[:, :p, :p] = fold["SNN"][None, :, :]
        for g, col in ((0, p), (1, p + 1)):
            cross = SNA_values[g].T
            G[:, :p, col] = cross
            G[:, col, :p] = cross
            G[:, col, col] = AA_values[g]
        rhs = np.zeros((n_models, p + 2), dtype=float)
        rhs[:, :p] = fold["SNy"][None, :]
        rhs[:, p] = Ay_values[0]
        rhs[:, p + 1] = Ay_values[1]
        coefficients = np.matmul(
            np.linalg.pinv(G), rhs[:, :, None]
        )[:, :, 0]

        test_idx = fold["test_idx"]
        Xte = X[test_idx]
        xres_te = Xte - fold["Nte"] @ bx
        safe_t = np.where(sd_t < 1e-12, 1.0, sd_t)
        safe_n = np.where(sd_n < 1e-12, 1.0, sd_n)
        a_te = xres_te / safe_t[None, :] * fold["target_te"][:, None]
        b_te = xres_te / safe_n[None, :] * (~fold["target_te"])[:, None]
        predictions = (
            fold["Nte"] @ coefficients[:, :p].T
            + a_te * coefficients[:, p][None, :]
            + b_te * coefficients[:, p + 1][None, :]
        )
        predictions[:, ~valid] = np.nan
        if not valid[baseline_idx]:
            raise ValueError(
                f"Frozen baseline {models[baseline_idx]} is not identifiable "
                f"in {context['family']} fold {fold['subject']}"
            )

        observed = fold["yte"]
        baseline_prediction = predictions[:, baseline_idx]
        null_prediction = fold["Nte"] @ fold["beta_null"]
        mse_all = np.mean(np.square(observed[:, None] - predictions), axis=0)
        baseline_all = float(np.mean(np.square(observed - baseline_prediction)))
        null_all = float(np.mean(np.square(observed - null_prediction)))
        if fold["target_te"].any():
            mask = fold["target_te"]
            mse_target = np.mean(
                np.square(observed[mask, None] - predictions[mask]), axis=0
            )
            baseline_target = float(np.mean(
                np.square(observed[mask] - baseline_prediction[mask])
            ))
        else:
            mse_target = np.full(n_models, np.nan)
            baseline_target = float("nan")
        if (~fold["target_te"]).any():
            mask = ~fold["target_te"]
            mse_nontarget = np.mean(
                np.square(observed[mask, None] - predictions[mask]), axis=0
            )
            baseline_nontarget = float(np.mean(
                np.square(observed[mask] - baseline_prediction[mask])
            ))
        else:
            mse_nontarget = np.full(n_models, np.nan)
            baseline_nontarget = float("nan")

        per_subject[si, :, 0] = baseline_all - mse_all
        per_subject[si, :, 1] = baseline_target - mse_target
        per_subject[si, :, 2] = baseline_nontarget - mse_nontarget
        per_subject[si, :, 3] = null_all - mse_all

    rows = []
    metric_names = list(METRICS)
    for mi, model in enumerate(models):
        row = {
            "model_family": context["family"],
            "model": model,
            "n_subjects_included": int(n_subjects),
        }
        for metric_index, name in enumerate(metric_names):
            values = per_subject[:, mi, metric_index]
            finite = np.isfinite(values)
            row[name] = float(np.mean(values[finite])) if finite.any() else float("nan")
            row[f"n_subjects_{name}"] = int(finite.sum())
        rows.append(row)
    return rows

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
    for iteration in range(1, reps + 1):
        shifted, offsets = circular_shift_predictors(raw, rng)
        # Critical ordering: rotate complete original blocks first, then apply
        # the frozen primary inclusion flag and the existing category validity rule.
        shifted_included = shifted[
            parse_bool_series(shifted["included_primary"])
        ].copy()
        shifted_included["physical_category_index"] = pd.to_numeric(
            shifted_included["physical_category_index"], errors="coerce"
        )
        shifted_included = shifted_included[
            shifted_included["physical_category_index"].notna()
        ].copy()
        for family, context in contexts.items():
            X_shifted = shifted_included.loc[
                context["row_indices"], context["models"]
            ].to_numpy(float)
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
                raise ValueError(
                    f"Cannot summarize null distribution for {obs['model_family']}/"
                    f"{obs['model']}/{metric_name}"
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
    pd.DataFrame(offset_rows).to_csv(
        output_dir / "pursue_circular_shift_block_offsets.tsv.gz",
        sep=chr(9), index=False, compression="gzip"
    )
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
        "block_offset_records": len(offset_rows),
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
