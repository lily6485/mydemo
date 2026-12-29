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


def build_family_context(
    data: pd.DataFrame, family: str, min_subjects: int
) -> dict:
    """Cache exact, fold-specific frozen nuisance designs for LOSO.

    The frozen nuisance builder uses training-fold categorical levels and
    training-only RT imputation. Those designs can differ across held-out
    participants, so each LOSO fold owns its own matrices and sufficient
    statistics; no global dummy matrix is substituted.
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
    folds = []
    for subject in subjects:
        test_mask = d["subject"].astype(str).eq(subject).to_numpy()
        train_mask = ~test_mask
        train_d, test_d = d.loc[train_mask], d.loc[test_mask]
        Ntr, Nte, rt_median, columns = make_pursue_nuisance(
            train_d, test_d,
            include_same_category=spec["include_same_category_nuisance"],
        )
        ytr = train_d["y"].to_numpy(float)
        yte = test_d["y"].to_numpy(float)
        target_tr = train_d["target"].to_numpy(bool)
        target_te = test_d["target"].to_numpy(bool)
        folds.append({
            "subject": subject,
            "train_idx": np.flatnonzero(train_mask),
            "test_idx": np.flatnonzero(test_mask),
            "Ntr": Ntr,
            "Nte": Nte,
            "ytr": ytr,
            "yte": yte,
            "target_tr": target_tr,
            "target_te": target_te,
            "pinv_Ntr": np.linalg.pinv(Ntr),
            "Nty": Ntr.T @ ytr,
            "Nte_y": Nte,
            "rt_median": rt_median,
            "columns": columns,
        })
    return {
        "family": family,
        "models": models,
        "data": d,
        "row_indices": d["_raw_index"].to_numpy(int),
        "subjects": subjects,
        "folds": folds,
    }

def evaluate_family_fast(context: dict, X: np.ndarray) -> list[dict]:
    """Vectorized per-fold LOSO evaluation with exact fold-specific nuisance coding."""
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
        Ntr, Nte = fold["Ntr"], fold["Nte"]
        ytr, yte = fold["ytr"], fold["yte"]
        target_tr, target_te = fold["target_tr"], fold["target_te"]
        Xtr = X[fold["train_idx"]]
        Xte = X[fold["test_idx"]]
        bx = fold["pinv_Ntr"] @ Xtr
        xrtr = Xtr - Ntr @ bx
        xrte = Xte - Nte @ bx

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

        p = Ntr.shape[1]
        m = len(models)
        G = np.zeros((m, p + 2, p + 2), dtype=float)
        base_gram = Ntr.T @ Ntr
        G[:, :p, :p] = base_gram[None, :, :]
        G[:, :p, p] = (Ntr.T @ A).T
        G[:, p, :p] = G[:, :p, p]
        G[:, :p, p + 1] = (Ntr.T @ B).T
        G[:, p + 1, :p] = G[:, :p, p + 1]
        G[:, p, p] = np.square(A).sum(axis=0)
        G[:, p + 1, p + 1] = np.square(B).sum(axis=0)
        rhs = np.zeros((m, p + 2), dtype=float)
        rhs[:, :p] = fold["Nty"][None, :]
        rhs[:, p] = (A * ytr[:, None]).sum(axis=0)
        rhs[:, p + 1] = (B * ytr[:, None]).sum(axis=0)
        coef = (np.linalg.pinv(G) @ rhs[:, :, None])[:, :, 0]

        pred = (
            Nte @ coef[:, :p].T
            + Ate * coef[:, p][None, :]
            + Bte * coef[:, p + 1][None, :]
        )
        pred[:, ~valid] = np.nan
        if not valid[baseline_idx]:
            raise ValueError(
                f"Frozen baseline {models[baseline_idx]} is not identifiable "
                f"in {context['family']} fold {fold['subject']}"
            )
        null_pred = Nte @ (fold["pinv_Ntr"] @ ytr)
        row = {"subject": fold["subject"], "predictions": pred,
               "observed": yte, "target": target_te, "null_prediction": null_pred}
        per_subject.append(row)

    metric_names = list(METRICS)
    values_by_model = {name: {metric: [] for metric in metric_names} for name in models}
    for fold in per_subject:
        y = fold["observed"]
        target = fold["target"]
        non = ~target
        baseline_pred = fold["predictions"][:, baseline_idx]
        null_pred = fold["null_prediction"]
        for mi, model in enumerate(models):
            pred = fold["predictions"][:, mi]
            if not np.isfinite(pred).all():
                continue
            values_by_model[model]["delta_vs_baseline_all"].append(
                metric(y, baseline_pred) - metric(y, pred)
            )
            values_by_model[model]["delta_vs_baseline_target"].append(
                metric(y, baseline_pred, target) - metric(y, pred, target)
            )
            values_by_model[model]["delta_vs_baseline_nontarget"].append(
                metric(y, baseline_pred, non) - metric(y, pred, non)
            )
            values_by_model[model]["improvement_vs_null_all"].append(
                metric(y, null_pred) - metric(y, pred)
            )
    rows = []
    for model in models:
        row = {
            "model_family": context["family"],
            "model": model,
            "n_subjects_included": len(context["subjects"]),
        }
        for name in metric_names:
            vals = np.asarray(values_by_model[model][name], dtype=float)
            row[name] = float(np.mean(vals)) if len(vals) else float("nan")
            row[f"n_subjects_{name}"] = int(len(vals))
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
    for iteration in range(1, reps + 1):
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
