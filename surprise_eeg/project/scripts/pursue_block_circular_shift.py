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


def evaluate_family(data: pd.DataFrame, family: str, min_subjects: int) -> list[dict]:
    spec = FAMILIES[family]
    models = spec["models"]
    d = data.copy().reset_index(drop=True)
    d["target"] = d["target_status"].astype(str).eq("rare_target")
    d["y"] = pd.to_numeric(d["CzPz_mean_300_600_uV"], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=["y", "physical_category_index"] + models).reset_index(drop=True)
    subjects = sorted(d["subject"].astype(str).unique())
    if len(subjects) < min_subjects:
        raise ValueError(
            f"Only {len(subjects)} included subjects for {family}; "
            f"minimum is {min_subjects}"
        )

    per_model: dict[str, dict[str, list[float]]] = {
        model: {name: [] for name in METRICS} for model in models
    }
    for held in subjects:
        test_mask = d["subject"].astype(str).eq(held).to_numpy()
        train_mask = ~test_mask
        train_d, test_d = d.loc[train_mask], d.loc[test_mask]
        n_train, n_test, _, _ = make_pursue_nuisance(
            train_d, test_d,
            include_same_category=spec["include_same_category_nuisance"],
        )
        train = {
            "N": n_train,
            "y": train_d["y"].to_numpy(float),
            "target": train_d["target"].to_numpy(bool),
        }
        test = {
            "N": n_test,
            "y": test_d["y"].to_numpy(float),
            "target": test_d["target"].to_numpy(bool),
        }
        for model in models:
            train[model] = pd.to_numeric(train_d[model], errors="raise").to_numpy(float)
            test[model] = pd.to_numeric(test_d[model], errors="raise").to_numpy(float)

        results, _ = fit_fold(train, test, models)
        baseline = results.get(spec["baseline"])
        if baseline is None:
            raise ValueError(
                f"Frozen baseline {spec['baseline']} is not identifiable "
                f"in {family}, held-out subject {held}"
            )
        baseline_prediction = baseline[0]
        null_prediction = results["nuisance_only"][0]
        y = test["y"]
        target = test["target"]
        non_target = ~target
        for model in models:
            result = results.get(model)
            if result is None:
                continue
            prediction, observed = result
            vals = {
                "delta_vs_baseline_all": metric(observed, baseline_prediction) - metric(observed, prediction),
                "delta_vs_baseline_target": metric(observed, baseline_prediction, target) - metric(observed, prediction, target),
                "delta_vs_baseline_nontarget": metric(observed, baseline_prediction, non_target) - metric(observed, prediction, non_target),
                "improvement_vs_null_all": metric(observed, null_prediction) - metric(observed, prediction),
            }
            for name, value in vals.items():
                if np.isfinite(value):
                    per_model[model][name].append(float(value))

    rows = []
    for model in models:
        row = {
            "model_family": family,
            "model": model,
            "n_subjects_included": int(d["subject"].nunique()),
        }
        for name in METRICS:
            vals = per_model[model][name]
            row[name] = float(np.mean(vals)) if vals else float("nan")
            row[f"n_subjects_{name}"] = len(vals)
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

    observed_rows = []
    observed_input = raw.copy()
    observed_input = observed_input[parse_bool_series(observed_input["included_primary"])].copy()
    observed_input["physical_category_index"] = pd.to_numeric(
        observed_input["physical_category_index"], errors="coerce"
    )
    for family in FAMILIES:
        observed_rows.extend(evaluate_family(observed_input, family, min_subjects))
    observed = pd.DataFrame(observed_rows)

    simulation_rows = []
    offset_audit = []
    for iteration in range(1, reps + 1):
        shifted, offsets = circular_shift_predictors(raw, rng)
        # Critical ordering: the complete raw 40-trial blocks are shifted first.
        # The frozen primary inclusion mask is applied only after the shift.
        shifted_included = shifted[
            parse_bool_series(shifted["included_primary"])
        ].copy()
        shifted_included["physical_category_index"] = pd.to_numeric(
            shifted_included["physical_category_index"], errors="coerce"
        )
        for family in FAMILIES:
            rows = evaluate_family(shifted_included, family, min_subjects)
            for row in rows:
                row["iteration"] = iteration
                simulation_rows.append(row)
        offsets_array = np.array([x["offset_trials"] for x in offsets], dtype=int)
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
    if len(sims) != reps * sum(len(v["models"]) for v in FAMILIES.values()):
        raise AssertionError("Simulation record count does not match reps x frozen models")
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
        "loso": "same frozen candidate formulas, CzPz_mean_300_600_uV outcome, nuisance coding, training-fold RT median imputation, residualization, within-condition scaling, and fit_fold implementation as the existing PURSUE LOSO",
        "n_raw_subjects": int(raw["subject"].nunique()),
        "n_raw_trials": int(len(raw)),
        "n_raw_blocks": int(raw.groupby(["subject", "candidate_block_index_from_digit1_runs"]).ngroups),
        "n_included_primary_trials": included_n,
        "n_included_primary_subjects": int(raw.loc[inclusion_before, "subject"].nunique()),
        "candidate_predictors": PREDICTORS,
        "families": {k: {"models": v["models"], "baseline": v["baseline"]} for k, v in FAMILIES.items()},
        "iteration_records": len(sims),
        "expected_iteration_records": reps * sum(len(v["models"]) for v in FAMILIES.values()),
        "offset_audit_records": len(offset_audit),
        "files": [
            "pursue_circular_shift_iteration_records.tsv.gz",
            "pursue_circular_shift_null_summary.tsv",
            "pursue_circular_shift_offset_audit.tsv",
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
