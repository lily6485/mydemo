#!/usr/bin/env python3
"""Exploratory within-block circular-shift negative control for PURSUE LOSO.

Candidate predictors are shifted independently within each participant x 40-trial
block. Outcomes, nuisance variables, baseline predictors, and row membership stay
fixed. Each replicate reruns the same outer-LOSO fit; all nuisance coding,
RT-imputation and regression coefficients are training-fold-only.

This is a post-outcome robustness analysis, not a preregistered test.
"""
from __future__ import annotations

import argparse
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

FAMILIES = {
    "target_status": {
        "models": TARGET_MODELS,
        "baseline": "inter_event_interval",
        "include_same_category": True,
    },
    "physical_category": {
        "models": CATEGORY_MODELS,
        "baseline": "same_category_interval",
        "include_same_category": False,
    },
}
OUTCOMES = ("all", "target", "nontarget")


def circular_shift_within_blocks(
    data: pd.DataFrame,
    predictor: str,
    *,
    rng: np.random.Generator,
    subject_col: str = "subject",
    block_col: str = "block",
    trial_col: str = "trial",
) -> tuple[pd.Series, list[dict]]:
    """Return one independently shifted predictor; never cross subject/block.

    Rows are sorted by trial for the circular operation and mapped back to their
    original index. Each group must contain exactly 40 unique ordered trials.
    """
    shifted = pd.to_numeric(data[predictor], errors="raise").copy()
    offsets: list[dict] = []
    grouped = data.groupby([subject_col, block_col], sort=True).groups
    for (subject, block), labels in grouped.items():
        group = data.loc[list(labels)].sort_values(trial_col)
        if len(group) != 40 or group[trial_col].nunique() != 40:
            raise ValueError(
                f"Expected exactly 40 unique trials for subject={subject}, block={block}; "
                f"got n={len(group)}, unique={group[trial_col].nunique()}"
            )
        offset = int(rng.integers(1, 40))
        values = pd.to_numeric(group[predictor], errors="raise").to_numpy(float)
        shifted.loc[group.index] = np.roll(values, offset)
        offsets.append({
            "subject": str(subject),
            "block": int(block),
            "predictor": predictor,
            "offset": offset,
        })
    return shifted, offsets


def evaluate_candidates(
    data: pd.DataFrame,
    *,
    family: str,
    candidates: list[str],
    baseline: str,
    include_same_category: bool,
) -> dict[str, dict[str, float | int]]:
    """Evaluate every independently shifted candidate in one LOSO pass.

    The fold nuisance design is built once, then the unchanged fit_fold routine
    fits the frozen baseline and all candidates for that family. This is
    algebraically the same set of per-candidate fits as repeated calls, while
    avoiding a 5–9x repeated fold loop for every replicate.
    """
    eligible = data[parse_bool_series(data["included_primary"])].copy()
    if family == "physical_category":
        eligible = eligible[eligible["physical_category_index"].notna()].copy()
    eligible = eligible.replace([np.inf, -np.inf], np.nan)
    eligible = eligible.dropna(subset=["y", baseline] + candidates).reset_index(drop=True)
    subjects = sorted(eligible.subject.astype(str).unique())
    accum = {
        candidate: {name: [] for name in OUTCOMES}
        for candidate in candidates
    }
    models = [baseline] + [candidate for candidate in candidates if candidate != baseline]
    for held in subjects:
        test_mask = eligible.subject.astype(str).eq(held).to_numpy()
        train_mask = ~test_mask
        train_d, test_d = eligible.loc[train_mask], eligible.loc[test_mask]
        n_train, n_test, _, _ = make_pursue_nuisance(
            train_d, test_d, include_same_category=include_same_category
        )
        train = {
            "N": n_train, "y": train_d["y"].to_numpy(float),
            "target": train_d["target"].to_numpy(bool),
        }
        test = {
            "N": n_test, "y": test_d["y"].to_numpy(float),
            "target": test_d["target"].to_numpy(bool),
        }
        for model in models:
            train[model] = train_d[model].to_numpy(float)
            test[model] = test_d[model].to_numpy(float)
        results, _ = fit_fold(train, test, models)
        baseline_result = results.get(baseline)
        if baseline_result is None:
            raise ValueError(f"Unidentifiable {family}/{baseline} in held-out {held}")
        base_pred = baseline_result[0]
        y, target = test["y"], test["target"]
        for candidate in candidates:
            result = results.get(candidate)
            if result is None:
                raise ValueError(f"Unidentifiable {family}/{candidate} in held-out {held}")
            pred = result[0]
            accum[candidate]["all"].append(metric(y, base_pred) - metric(y, pred))
            accum[candidate]["target"].append(metric(y, base_pred, target) - metric(y, pred, target))
            accum[candidate]["nontarget"].append(metric(y, base_pred, ~target) - metric(y, pred, ~target))
    if not subjects:
        raise ValueError(f"No primary-included subjects for {family}")
    output: dict[str, dict[str, float | int]] = {}
    for candidate, outcomes in accum.items():
        output[candidate] = {}
        for outcome, values in outcomes.items():
            finite = np.asarray(values, dtype=float)
            finite = finite[np.isfinite(finite)]
            output[candidate][outcome] = float(np.mean(finite)) if len(finite) else float("nan")
            output[candidate][f"n_valid_subjects_{outcome}"] = int(len(finite))
    return output


def load_analysis_table(results_dir: Path) -> pd.DataFrame:
    raw = pd.read_csv(results_dir / "pursue_trial_level_eeg.tsv.gz", sep=chr(9))
    required = [
        "subject", "target_status", "physical_category_index",
        "candidate_block_index_from_digit1_runs", "candidate_task_trial_index",
        "rt_s", "same_category_as_previous", "CzPz_mean_300_600_uV",
        "included_primary",
    ] + TARGET_MODELS + CATEGORY_MODELS
    missing = [col for col in required if col not in raw]
    if missing:
        raise ValueError(f"Missing required trial-table columns: {missing}")
    raw["block"] = pd.to_numeric(
        raw["candidate_block_index_from_digit1_runs"], errors="raise"
    ).astype(int)
    raw["trial"] = pd.to_numeric(
        raw["candidate_task_trial_index"], errors="raise"
    ).astype(int)
    raw["physical_category_index"] = pd.to_numeric(
        raw["physical_category_index"], errors="coerce"
    )
    raw["included_primary"] = parse_bool_series(raw["included_primary"])
    raw["target"] = raw["target_status"].eq("rare_target")
    raw["y"] = pd.to_numeric(raw["CzPz_mean_300_600_uV"], errors="coerce")
    for family in FAMILIES.values():
        for col in family["models"]:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan)
    # Keep every sequence row here: shift on all 40 physical trials first,
    # then restrict the LOSO fit to the frozen primary-inclusion mask.
    return raw.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--replicate-start", type=int, default=1, help="Global 1-based replicate index for this shard")
    ap.add_argument("--smoke", action="store_true", help="Run 2 replicates and first 2 subjects only")
    args = ap.parse_args()
    if args.replicates < 2:
        raise ValueError("--replicates must be >= 2")
    if args.replicate_start < 1:
        raise ValueError("--replicate-start must be >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_analysis_table(args.results_dir)
    if args.smoke:
        args.replicates = 2
        keep = sorted(data.subject.astype(str).unique())[:2]
        data = data[data.subject.astype(str).isin(keep)].copy()
    if not args.smoke and data.subject.nunique() != 270:
        raise ValueError(f"Expected pinned PURSUE primary cohort (270 subjects), got {data.subject.nunique()}")
    if not args.smoke:
        counts = data.groupby(["subject", "block"]).size()
        if not counts.eq(40).all():
            raise ValueError("Every included participant x block group must contain exactly 40 rows")

    rng = np.random.default_rng(args.seed)
    null_rows: list[dict] = []
    offset_counts: dict[tuple[str, str, int], int] = {}
    observed_rows: list[dict] = []
    for family_name, spec in FAMILIES.items():
        baseline = spec["baseline"]
        candidates = [m for m in spec["models"] if m != baseline]
        observed = evaluate_candidates(
            data, family=family_name, candidates=candidates, baseline=baseline,
            include_same_category=spec["include_same_category"],
        )
        for candidate, outcomes in observed.items():
            for outcome in OUTCOMES:
                observed_rows.append({
                    "family": family_name, "candidate": candidate,
                    "outcome": outcome, "observed_delta_mse": outcomes[outcome],
                    "n_valid_subjects": outcomes[f"n_valid_subjects_{outcome}"],
                })
        print(f"Observed LOSO complete: {family_name}", flush=True)

    for rep in range(args.replicates):
        global_replicate = args.replicate_start + rep
        print(f"shift replicate {global_replicate} (shard {rep + 1}/{args.replicates})", flush=True)
        for family_name, spec in FAMILIES.items():
            baseline = spec["baseline"]
            candidates = [m for m in spec["models"] if m != baseline]
            shifted = data.copy()
            # Each candidate receives its own independent non-zero shift in
            # every participant × original block. The baseline stays fixed.
            for candidate in candidates:
                shifted_values, offsets = circular_shift_within_blocks(
                    shifted, candidate, rng=rng
                )
                shifted[candidate] = shifted_values
                for item in offsets:
                    key = (family_name, candidate, int(item["offset"]))
                    offset_counts[key] = offset_counts.get(key, 0) + 1
            scores = evaluate_candidates(
                shifted, family=family_name, candidates=candidates,
                baseline=baseline,
                include_same_category=spec["include_same_category"],
            )
            for candidate, outcomes in scores.items():
                for outcome in OUTCOMES:
                    null_rows.append({
                        "replicate": global_replicate, "family": family_name,
                        "candidate": candidate, "outcome": outcome,
                        "shifted_delta_mse": outcomes[outcome],
                        "n_valid_subjects": outcomes[f"n_valid_subjects_{outcome}"],
                    })

    null = pd.DataFrame(null_rows)
    observed = pd.DataFrame(observed_rows)
    summaries = []
    for (family, candidate, outcome), group in null.groupby(
        ["family", "candidate", "outcome"], sort=True
    ):
        obs = float(observed.loc[
            (observed.family == family) & (observed.candidate == candidate)
            & (observed.outcome == outcome), "observed_delta_mse"
        ].iloc[0])
        vals = group.shifted_delta_mse.to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals) != args.replicates:
            raise ValueError(
                f"Incomplete finite null distribution for {family}/{candidate}/{outcome}: "
                f"{len(vals)} of {args.replicates}"
            )
        q95 = float(np.quantile(vals, .95))
        summaries.append({
            "family": family, "candidate": candidate, "outcome": outcome,
            "n_shift_replicates": int(len(vals)),
            "n_valid_subjects_observed": int(observed.loc[
                (observed.family == family) & (observed.candidate == candidate)
                & (observed.outcome == outcome), "n_valid_subjects"
            ].iloc[0]),
            "n_valid_subjects_per_null_replicate_min": int(group.n_valid_subjects.min()),
            "n_valid_subjects_per_null_replicate_max": int(group.n_valid_subjects.max()),
            "observed_delta_mse": obs,
            "shift_null_mean": float(np.mean(vals)),
            "shift_null_sd": float(np.std(vals, ddof=1)),
            "shift_null_q95": q95,
            "empirical_upper_tail_p": float((1 + np.sum(vals >= obs)) / (len(vals) + 1)),
            "observed_exceeds_shift_q95": bool(obs > q95),
            "monte_carlo_se_q95_approx": float(np.sqrt(.95 * .05 / len(vals))),
            "seed": args.seed,
        })
    pd.DataFrame(summaries).to_csv(
        args.output_dir / "pursue_circular_shift_summary.tsv", sep="\t", index=False
    )
    null.to_csv(args.output_dir / "pursue_circular_shift_null_distribution.tsv", sep="\t", index=False)
    observed.to_csv(args.output_dir / "pursue_circular_shift_observed_loso.tsv", sep="\t", index=False)
    offset_hist = [
        {"family": key[0], "candidate": key[1], "offset": key[2], "count": count}
        for key, count in sorted(offset_counts.items())
    ]
    pd.DataFrame(offset_hist).to_csv(
        args.output_dir / "pursue_circular_shift_offset_histogram.tsv",
        sep="\t", index=False
    )
    report = {
        "experiment_name": "PURSUE within-block circular-shift temporal-alignment negative control 20",
        "dataset": "PURSUE ds007056 / on007056",
        "analysis": "within-participant x 40-trial-block circular shift of candidate predictors",
        "status": "exploratory_post_outcome_robustness_test",
        "n_subjects": int(data.subject.nunique()),
        "n_trials": int(len(data)),
        "replicates": args.replicates,
        "replicate_start": args.replicate_start,
        "replicate_end": args.replicate_start + args.replicates - 1,
        "seed": args.seed,
        "offset_rule": "independent non-zero integer offset 1..39 for every participant x block x non-baseline candidate x replicate",
        "fixed": ["EEG outcome", "target/category nuisance", "RT", "trial/block/participant membership", "family baseline predictor"],
        "refit": "full leave-one-subject-out pipeline per family and replicate, fitting all independently shifted candidates together; nuisance coding, RT imputation and coefficients training-fold-only",
        "comparison": "real unshifted participant-mean delta MSE versus empirical shifted-null delta-MSE distribution; reports empirical upper-tail p and candidate check requires observed > shifted-null 95th percentile",
        "caution": "This is not preregistered, does not establish causality, and does not replace ICA, model-recovery, or multiplicity gates. Primary Holm-adjusted PURSUE tests must also pass before any candidate is described as passing.",
        "smoke_test": bool(args.smoke),
    }
    (args.output_dir / "pursue_circular_shift_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
