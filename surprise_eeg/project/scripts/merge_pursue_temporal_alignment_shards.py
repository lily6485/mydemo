#!/usr/bin/env python3
"""Merge independently seeded PURSUE temporal-alignment null shards.

The merger refuses missing/overlapping replicate IDs, inconsistent observed
LOSO estimates, non-finite null values, incomplete candidate/outcome grids,
or shards that do not describe the pinned 270-person cohort.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "report": "pursue_circular_shift_report.json",
    "null": "pursue_circular_shift_null_distribution.tsv",
    "observed": "pursue_circular_shift_observed_loso.tsv",
    "offsets": "pursue_circular_shift_offset_histogram.tsv",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--expected-replicates", type=int, default=2000)
    args = ap.parse_args()
    if args.expected_replicates < 2:
        raise ValueError("--expected-replicates must be >= 2")

    report_paths = sorted(args.input_dir.glob(f"*/{FILES['report']}"))
    if not report_paths:
        raise FileNotFoundError(f"No shard reports under {args.input_dir}")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in report_paths]
    if any(r.get("smoke_test") for r in reports):
        raise ValueError("Smoke-test shards cannot be merged into formal results")
    if any(r.get("n_subjects") != 270 or r.get("n_trials") != 54000 for r in reports):
        raise ValueError("Every shard must use the complete pinned 270-subject, 54000-trial cohort")

    null_parts, observed_parts, offset_parts = [], [], []
    seen_ranges, seen_seeds = [], []
    for report_path, report in zip(report_paths, reports, strict=True):
        root = report_path.parent
        start, end = int(report["replicate_start"]), int(report["replicate_end"])
        reps, seed = int(report["replicates"]), int(report["seed"])
        if end - start + 1 != reps:
            raise ValueError(f"Inconsistent replicate range in {report_path}")
        seen_ranges.append((start, end))
        seen_seeds.append(seed)
        null = pd.read_csv(root / FILES["null"], sep="\t")
        observed = pd.read_csv(root / FILES["observed"], sep="\t")
        offsets = pd.read_csv(root / FILES["offsets"], sep="\t")
        expected_keys = set(range(start, end + 1))
        if set(null.replicate.unique()) != expected_keys:
            raise ValueError(f"Replicate IDs do not match report range in {root}")
        if len(null) != reps * 39:
            raise ValueError(f"Expected {reps * 39} null rows in {root}, got {len(null)}")
        if len(observed) != 39:
            raise ValueError(f"Expected 39 observed rows in {root}, got {len(observed)}")
        if null.shifted_delta_mse.isna().any() or not np.isfinite(null.shifted_delta_mse).all():
            raise ValueError(f"Non-finite null values in {root}")
        if not observed.observed_delta_mse.map(np.isfinite).all():
            raise ValueError(f"Non-finite observed values in {root}")
        null_parts.append(null)
        observed_parts.append(observed)
        offset_parts.append(offsets)

    ranges = sorted(seen_ranges)
    expected_start = 1
    for start, end in ranges:
        if start != expected_start:
            raise ValueError(f"Replicate coverage gap/overlap: expected {expected_start}, found {start}")
        expected_start = end + 1
    if expected_start != args.expected_replicates + 1:
        raise ValueError(f"Coverage ends at {expected_start - 1}, expected {args.expected_replicates}")
    if len(set(seen_seeds)) != len(seen_seeds):
        raise ValueError("Shard seeds must be unique")

    null = pd.concat(null_parts, ignore_index=True)
    observed_parts = [
        part.sort_values(["family", "candidate", "outcome"]).reset_index(drop=True)
        for part in observed_parts
    ]
    observed = observed_parts[0].copy()
    observed_values = [part.observed_delta_mse.to_numpy(float) for part in observed_parts]
    for other in observed_parts[1:]:
        if not observed[["family", "candidate", "outcome"]].equals(
            other[["family", "candidate", "outcome"]]
        ):
            raise ValueError("Observed LOSO candidate/outcome grids differ between shards")
        if not observed.n_valid_subjects.equals(other.n_valid_subjects):
            raise ValueError("Observed LOSO valid-subject counts differ between shards")
        if not np.allclose(
            observed.observed_delta_mse.to_numpy(float),
            other.observed_delta_mse.to_numpy(float),
            rtol=0, atol=1e-8,
        ):
            raise ValueError("Observed LOSO results differ between shards beyond atol=1e-8")
    # Average the numerically equivalent observed estimates across runners so
    # the merged report is not arbitrarily anchored to the first shard.
    observed["observed_delta_mse"] = np.mean(np.vstack(observed_values), axis=0)
    if null.duplicated(["replicate", "family", "candidate", "outcome"]).any():
        raise ValueError("Duplicate replicate/family/candidate/outcome rows")
    if len(null) != args.expected_replicates * 39:
        raise ValueError(f"Expected {args.expected_replicates * 39} merged null rows, got {len(null)}")
    if null.groupby(["family", "candidate", "outcome"]).replicate.nunique().ne(args.expected_replicates).any():
        raise ValueError("At least one candidate/outcome lacks the full replicate set")

    summaries = []
    for (family, candidate, outcome), group in null.groupby(
        ["family", "candidate", "outcome"], sort=True
    ):
        obs = float(observed.loc[
            (observed.family == family) & (observed.candidate == candidate)
            & (observed.outcome == outcome), "observed_delta_mse"
        ].iloc[0])
        vals = group.shifted_delta_mse.to_numpy(float)
        n = len(vals)
        q95 = float(np.quantile(vals, .95))
        summaries.append({
            "family": family, "candidate": candidate, "outcome": outcome,
            "n_shift_replicates": n,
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
            "empirical_upper_tail_p": float((1 + np.sum(vals >= obs)) / (n + 1)),
            "observed_exceeds_shift_q95": bool(obs > q95),
            "monte_carlo_se_q95_approx": float(np.sqrt(.95 * .05 / n)),
        })
    # Sum per-shard offset histograms rather than counting histogram rows.
    offsets = pd.concat(offset_parts, ignore_index=True).groupby(
        ["family", "candidate", "offset"], as_index=False
    )["count"].sum()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    null.sort_values(["replicate", "family", "candidate", "outcome"]).to_csv(
        args.output_dir / FILES["null"], sep="\t", index=False
    )
    observed.to_csv(args.output_dir / FILES["observed"], sep="\t", index=False)
    pd.DataFrame(summaries).to_csv(
        args.output_dir / "pursue_circular_shift_summary.tsv", sep="\t", index=False
    )
    offsets.to_csv(args.output_dir / FILES["offsets"], sep="\t", index=False)
    final_report = {
        "experiment_name": "PURSUE within-block circular-shift temporal-alignment negative control 20",
        "dataset": "PURSUE ds007056 / on007056",
        "status": "PASS",
        "analysis": "independently seeded within-participant x 40-trial-block circular-shift null, merged across shards",
        "n_subjects": 270,
        "n_trials": 54000,
        "formal_replicates": args.expected_replicates,
        "replicate_ids": [1, args.expected_replicates],
        "n_shards": len(reports),
        "merge_validation": {
            "observed_loso_atol": 1e-8,
            "observed_loso_aggregation": "mean across numerically equivalent shard estimates",
            "max_observed_loso_abs_difference": float(np.max(np.ptp(np.vstack(observed_values), axis=0))),
        },
        "shard_ranges": [list(x) for x in ranges],
        "shard_seeds": seen_seeds,
        "null_distribution_rows": len(null),
        "summary_rows": len(summaries),
        "offset_rule": reports[0]["offset_rule"],
        "caution": "Post-outcome exploratory robustness test; not causal, not preregistered, and does not replace ICA, model-recovery, primary Holm multiplicity, or human adjudication gates.",
        "smoke_test": False,
    }
    (args.output_dir / "pursue_circular_shift_report.json").write_text(
        json.dumps(final_report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(final_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
