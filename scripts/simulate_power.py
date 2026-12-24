#!/usr/bin/env python3
"""Design-stage simulation for participant-held-out incremental prediction.

Synthetic data only. This is not an empirical result or a confirmatory power
analysis. It provides a reproducible code-path/design sensitivity check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def one_replication(n_subjects: int, beta_memory: float, beta_passive: float,
                    rng: np.random.Generator, test_fraction: float = 0.25
                    ) -> tuple[float, float, float]:
    cov = np.array([
        [1.00, .25, .15, .20, .20, .15],
        [.25, 1.00, .10, .15, .15, .20],
        [.15, .10, 1.00, .20, .10, .10],
        [.20, .15, .20, 1.00, .20, .20],
        [.20, .15, .10, .20, 1.00, .55],
        [.15, .20, .10, .20, .55, 1.00],
    ])
    x = rng.multivariate_normal(np.zeros(6), cov, size=n_subjects)
    nuisance, memory, passive = x[:, :4], x[:, 4], x[:, 5]
    y = (.20 * nuisance[:, 0] - .15 * nuisance[:, 1]
         + .10 * nuisance[:, 2] + beta_memory * memory
         + beta_passive * passive + rng.normal(size=n_subjects))
    groups = np.arange(n_subjects)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_fraction,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    train, test = next(splitter.split(x, y, groups))
    baseline = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    augmented = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    baseline.fit(nuisance[train], y[train])
    augmented.fit(x[train], y[train])
    base_r2 = float(r2_score(y[test], baseline.predict(nuisance[test])))
    aug_r2 = float(r2_score(y[test], augmented.predict(x[test])))
    return base_r2, aug_r2, aug_r2 - base_r2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-subjects", type=int, default=64)
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--memory-effects", type=float, nargs="+", default=[0.0, 0.10, 0.20])
    parser.add_argument("--passive-effect", type=float, default=0.0)
    args = parser.parse_args()
    if args.n_subjects < 20 or args.replicates < 500:
        raise ValueError("Use at least 20 subjects and 500 replicates")

    rng = np.random.default_rng(args.seed)
    scenarios = []
    for effect in args.memory_effects:
        estimates = np.asarray([
            one_replication(args.n_subjects, effect, args.passive_effect, rng)
            for _ in range(args.replicates)
        ])
        delta = estimates[:, 2]
        scenarios.append({
            "n_subjects": args.n_subjects,
            "replicates": args.replicates,
            "memory_beta_standardized": effect,
            "passive_beta_standardized": args.passive_effect,
            "mean_baseline_test_r2": float(estimates[:, 0].mean()),
            "mean_augmented_test_r2": float(estimates[:, 1].mean()),
            "mean_delta_r2": float(delta.mean()),
            "median_delta_r2": float(np.median(delta)),
            "delta_r2_simulation_interval_95": [float(v) for v in np.quantile(delta, [.025, .975])],
            "proportion_delta_r2_positive": float(np.mean(delta > 0)),
            "interpretation": "synthetic_design_simulation_not_empirical_result",
        })
    result = {
        "simulation_type": "synthetic participant-level grouped train-test simulation",
        "seed": args.seed,
        "n_subjects": args.n_subjects,
        "replicates_per_scenario": args.replicates,
        "test_fraction": .25,
        "ridge_alpha": 1.0,
        "scenarios": scenarios,
        "limitations": [
            "Not calibrated to empirical ds003838 covariances or missingness.",
            "One participant-level observation per subject, not the repeated split-direction rows.",
            "One grouped train-test split, not nested grouped cross-validation.",
            "Positive delta-R2 frequency is not a formal type-I-error-controlled power estimate.",
            "Use for code-path checks and rough design sensitivity only.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
