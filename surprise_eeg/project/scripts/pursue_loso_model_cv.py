#!/usr/bin/env python3
"""Frozen-candidate LOSO evaluation on PURSUE as the independent EEG cohort.

This transfers the already specified ERP CORE candidate formulas unchanged.
Only nuisance and regression coefficients are fitted within each PURSUE
outer training fold. Literal A-E stimulus identities are never used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.erp_core_model_cv import (
    MODELS as TARGET_MODELS,
    fit_fold,
    holm_adjust,
    metric,
)

CATEGORY_MODELS = [
    "same_category_interval",
    "immediate_repetition",
    "recent_window_categorical",
    "recursive_categorical",
    "leaky_dirichlet_predictive",
    "leaky_dirichlet_KL",
]



def parse_bool_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y"})


def make_pursue_nuisance(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    include_same_category: bool,
) -> tuple[np.ndarray, np.ndarray, float, list[str]]:
    """Construct train-only coding, scaling and RT imputation for a PURSUE fold."""
    categorical = ["target_status", "physical_category_index", "block"]
    missing = [c for c in categorical + ["rt_s"] if c not in train or c not in test]
    if missing:
        raise ValueError(f"Missing PURSUE nuisance columns: {missing}")

    train_cat = train[categorical].astype(str)
    test_cat = test[categorical].astype(str)
    x_train = pd.get_dummies(
        train_cat, columns=categorical, drop_first=True, dtype=float
    )
    x_test = pd.get_dummies(
        test_cat, columns=categorical, drop_first=True, dtype=float
    ).reindex(columns=x_train.columns, fill_value=0.0)

    rt_train = pd.to_numeric(train["rt_s"], errors="coerce")
    rt_test = pd.to_numeric(test["rt_s"], errors="coerce")
    rt_median = float(rt_train.median()) if rt_train.notna().any() else 0.0
    x_train["rt_s"] = rt_train.fillna(rt_median).to_numpy()
    x_test["rt_s"] = rt_test.fillna(rt_median).to_numpy()

    columns = list(x_train.columns)
    if include_same_category:
        x_train["same_category_as_previous"] = pd.to_numeric(
            train["same_category_as_previous"], errors="coerce"
        ).fillna(0).to_numpy()
        x_test["same_category_as_previous"] = pd.to_numeric(
            test["same_category_as_previous"], errors="coerce"
        ).fillna(0).to_numpy()
        columns.append("same_category_as_previous")

    x_train.insert(0, "intercept", 1.0)
    x_test.insert(0, "intercept", 1.0)
    columns = ["intercept"] + columns
    x_train = x_train.astype(float)
    x_test = x_test.astype(float)
    return x_train.to_numpy(), x_test.to_numpy(), rt_median, columns


def run_family(
    data: pd.DataFrame,
    *,
    family: str,
    models: list[str],
    baseline_name: str,
    include_same_category_nuisance: bool,
    bootstrap: int,
    seed: int,
    output_dir: Path,
) -> dict:
    score_rows: list[dict] = []
    prediction_rows: list[dict] = []
    subjects = sorted(data["subject"].astype(str).unique())
    if len(subjects) < 10:
        raise ValueError(f"Only {len(subjects)} PURSUE subjects for {family} family")

    d = data.copy().reset_index(drop=True)
    missing_models = [model for model in models if model not in d.columns]
    if missing_models:
        raise ValueError(f"Missing frozen {family} predictors: {missing_models}")
    d["target"] = d["target_status"].eq("rare_target")
    d["y"] = pd.to_numeric(d["CzPz_mean_300_600_uV"], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["y"] + models).reset_index(drop=True)
    subjects = sorted(d["subject"].astype(str).unique())

    for held in subjects:
        test_mask = d["subject"].astype(str).eq(held).to_numpy()
        train_mask = ~test_mask
        train_d = d.loc[train_mask]
        test_d = d.loc[test_mask]
        n_train, n_test, rt_median, nuisance_columns = make_pursue_nuisance(
            train_d,
            test_d,
            include_same_category=include_same_category_nuisance,
        )
        train = {
            "N": n_train,
            "y": d.loc[train_mask, "y"].to_numpy(float),
            "target": d.loc[train_mask, "target"].to_numpy(bool),
        }
        test = {
            "N": n_test,
            "y": d.loc[test_mask, "y"].to_numpy(float),
            "target": d.loc[test_mask, "target"].to_numpy(bool),
        }
        for model in models:
            train[model] = pd.to_numeric(d.loc[train_mask, model], errors="raise").to_numpy(float)
            test[model] = pd.to_numeric(d.loc[test_mask, model], errors="raise").to_numpy(float)

        results, _ = fit_fold(train, test, models)
        baseline_result = results.get(baseline_name)
        if baseline_result is None:
            raise ValueError(
                f"Frozen baseline {baseline_name} is not identifiable in {family} fold {held}"
            )
        baseline_prediction = baseline_result[0]
        null_prediction = results["nuisance_only"][0]
        y = test["y"]
        target = test["target"]
        non_target = ~target
        row_index = np.flatnonzero(test_mask)

        for model, result in results.items():
            if model == "nuisance_only" or result is None:
                continue
            prediction, observed = result
            score_rows.append({
                "dataset": "PURSUE",
                "model_family": family,
                "subject": held,
                "model": model,
                "baseline_model": baseline_name,
                "n_trials": int(len(observed)),
                "n_target_trials": int(target.sum()),
                "n_nontarget_trials": int(non_target.sum()),
                "rt_imputation_median_training_s": rt_median,
                "nuisance_columns": "|".join(nuisance_columns),
                "mse_all": metric(observed, prediction),
                "mse_target": metric(observed, prediction, target),
                "mse_nontarget": metric(observed, prediction, non_target),
                "delta_vs_baseline_all": metric(observed, baseline_prediction) - metric(observed, prediction),
                "delta_vs_baseline_target": metric(observed, baseline_prediction, target) - metric(observed, prediction, target),
                "delta_vs_baseline_nontarget": metric(observed, baseline_prediction, non_target) - metric(observed, prediction, non_target),
                "improvement_vs_null_all": metric(observed, null_prediction) - metric(observed, prediction),
            })
            if len(prediction) != len(row_index) or len(observed) != len(row_index):
                raise ValueError(
                    f"{family} fold {held} returned misaligned held-out rows for {model}: "
                    f"indices={len(row_index)}, predictions={len(prediction)}, observed={len(observed)}"
                )
            for idx, predicted, actual in zip(row_index, prediction, observed):
                record = d.iloc[idx]
                prediction_rows.append({
                    "dataset": "PURSUE",
                    "model_family": family,
                    "subject": held,
                    "row_index": int(idx),
                    "model": model,
                    "observed_P3_uV": float(actual),
                    "predicted_P3_uV": float(predicted),
                    "target_status": str(record["target_status"]),
                    "physical_category_index": str(record["physical_category_index"]),
                    "block": int(record["block"]),
                    "trial": int(record["trial"]),
                })
        print(
            f"{family}: held-out={held}, n={len(test_d)}; "
            f"training-only RT median={rt_median:.6g}s",
            flush=True,
        )

    scores = pd.DataFrame(score_rows)
    predictions = pd.DataFrame(prediction_rows)
    stem = "pursue_target_status" if family == "target_status" else "pursue_physical_category"
    scores.to_csv(output_dir / f"{stem}_loso_model_scores.tsv", sep="\t", index=False)
    predictions.to_csv(output_dir / f"{stem}_loso_trial_predictions.tsv", sep="\t", index=False)

    rng = np.random.default_rng(seed)
    bootstrap_rows: list[dict] = []
    metrics = [
        "delta_vs_baseline_all",
        "delta_vs_baseline_target",
        "delta_vs_baseline_nontarget",
        "improvement_vs_null_all",
    ]
    for metric_name in metrics:
        family_entries: list[dict] = []
        for model in sorted(scores["model"].unique()):
            values = scores.loc[scores["model"].eq(model), metric_name].dropna().to_numpy(float)
            if not len(values):
                continue
            draws = rng.choice(values, size=(bootstrap, len(values)), replace=True).mean(axis=1)
            p_lo = (1 + int(np.sum(draws <= 0))) / (bootstrap + 1)
            p_hi = (1 + int(np.sum(draws >= 0))) / (bootstrap + 1)
            family_entries.append({
                "dataset": "PURSUE",
                "model_family": family,
                "model": model,
                "outcome": metric_name,
                "n_subjects": int(len(values)),
                "mean": float(values.mean()),
                "ci95_low": float(np.quantile(draws, 0.025)),
                "ci95_high": float(np.quantile(draws, 0.975)),
                "p_bootstrap_two_sided": float(min(1.0, 2 * min(p_lo, p_hi))),
                "bootstrap_reps": bootstrap,
                "seed": seed,
            })
        if family_entries:
            adjusted = holm_adjust([row["p_bootstrap_two_sided"] for row in family_entries])
            for row, p_adjusted in zip(family_entries, adjusted):
                row["p_holm_within_outcome_family"] = float(p_adjusted)
                row["holm_family_n"] = len(family_entries)
                bootstrap_rows.append(row)

    pd.DataFrame(bootstrap_rows).to_csv(
        output_dir / f"{stem}_loso_paired_bootstrap.tsv", sep="\t", index=False
    )
    return {
        "dataset_role": "independent PURSUE evaluation; candidate predictor formulas frozen before EEG outcome evaluation",
        "model_family": family,
        "n_subjects": int(d["subject"].nunique()),
        "n_trials": int(len(d)),
        "models": models,
        "baseline_model": baseline_name,
        "nuisance": [
            "target_status",
            "numeric physical_category_index",
            "block",
            "RT (training-fold median imputation)",
            "same_category_as_previous" if include_same_category_nuisance else "omitted because immediate_repetition is an explicit candidate",
        ],
        "cv": "leave-one-subject-out",
        "outer_fold": "all dummy columns, RT median, nuisance regression, within-condition predictor scaling, and model coefficients are fitted using training participants only",
        "bootstrap_reps": bootstrap,
        "seed": seed,
        "multiplicity": "two-sided participant-bootstrap sign probabilities are Holm-adjusted across the fixed candidate models within family and metric; percentile 95% intervals are marginal",
        "letter_identity": "not used; PURSUE stimulus categories remain numeric because exact A-E acquisition mapping is not verified",
        "ica_status": "pre-ICA exploratory result until blinded component review and adjudication are complete",
        "no_pursue_parameter_tuning": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.results_dir / "pursue_trial_level_eeg.tsv.gz", sep="\t")
    required = [
        "subject", "target_status", "physical_category_index",
        "candidate_block_index_from_digit1_runs", "candidate_task_trial_index",
        "rt_s", "same_category_as_previous", "CzPz_mean_300_600_uV",
        "included_primary",
    ] + TARGET_MODELS + CATEGORY_MODELS
    missing = [column for column in required if column not in raw]
    if missing:
        raise ValueError(f"PURSUE trial table is missing required fields: {missing}")
    raw["block"] = pd.to_numeric(
        raw["candidate_block_index_from_digit1_runs"], errors="raise"
    ).astype(int)
    raw["trial"] = pd.to_numeric(
        raw["candidate_task_trial_index"], errors="raise"
    ).astype(int)
    raw["physical_category_index"] = pd.to_numeric(
        raw["physical_category_index"], errors="coerce"
    ).astype("Int64")
    included = raw[parse_bool_series(raw["included_primary"])].copy()
    included = included[included["physical_category_index"].notna()].copy()

    target_report = run_family(
        included,
        family="target_status",
        models=TARGET_MODELS,
        baseline_name="inter_event_interval",
        include_same_category_nuisance=True,
        bootstrap=args.bootstrap,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    category_report = run_family(
        included,
        family="physical_category",
        models=CATEGORY_MODELS,
        baseline_name="same_category_interval",
        include_same_category_nuisance=False,
        bootstrap=args.bootstrap,
        seed=args.seed + 1,
        output_dir=args.output_dir,
    )

    report = {
        "dataset": "PURSUE P300 (ds007056 / on007056)",
        "dataset_role": "independent EEG evaluation cohort; not used to tune candidate model formulas",
        "source_commit": "e23b1711983de2561c7dc40cc2736ed346a8d651",
        "n_complete_sequences": int(raw["subject"].nunique()),
        "n_formal_trials": int(len(raw)),
        "n_included_primary_trials": int(len(included)),
        "n_participants_included_primary": int(included["subject"].nunique()),
        "target_status_family": target_report,
        "physical_category_family": category_report,
        "decision_caution": "No candidate is declared a winner. These are pre-ICA estimates and remain exploratory until blinded artifact review is complete. Sequence overlap and simulation identifiability remain relevant.",
        "no_parameter_tuning_on_pursue": True,
    }
    (args.output_dir / "pursue_loso_model_cv_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
