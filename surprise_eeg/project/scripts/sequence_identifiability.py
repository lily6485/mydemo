#!/usr/bin/env python3
"""Sequence-only prediction similarity and nuisance-adjusted synthetic recovery."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

from cogsci_surprise.models import (
    fixed_base_rate, inter_event_interval_surprise, recent_window,
    recursive_learning, leaky_beta_bernoulli, leaky_beta_kl_surprise,
    adaptive_shannon_surprise, beta_posterior_kl_surprise,
    changepoint_predictive_surprise, released_changepoint_predictive_surprise,
    retrospective_global_shannon_surprise,
)
from cogsci_surprise.categorical_models import (
    fixed_uniform_surprise, same_category_interval, immediate_repetition,
    recent_window_categorical, recursive_categorical,
    leaky_dirichlet_predictive, leaky_dirichlet_kl,
)

BINARY_NAMES = [
    "fixed_base_rate", "retrospective_global_shannon", "inter_event_interval", "recent_window",
    "recursive_learning", "leaky_beta_predictive", "leaky_beta_KL",
    "adaptive_shannon_w20", "beta_posterior_KL_flat_prior",
    "changepoint_BoCPD_corrected", "changepoint_released_code",
]
RECOVERY_NAMES = [
    "inter_event_interval", "recent_window", "recursive_learning",
    "leaky_beta_predictive", "leaky_beta_KL", "adaptive_shannon_w20",
    "beta_posterior_KL_flat_prior", "changepoint_BoCPD_corrected",
    "changepoint_released_code",
]
CATEGORICAL_NAMES = [
    "fixed_uniform_surprise", "same_category_interval", "immediate_repetition",
    "recent_window_categorical", "recursive_categorical",
    "leaky_dirichlet_predictive", "leaky_dirichlet_KL",
]


def _run_lengths_ok(text, expected_runs=5, expected_length=40):
    parts = str(text).split(";") if pd.notna(text) and str(text) else []
    return len(parts) == expected_runs and all(p.endswith(f":{expected_length}") for p in parts)


def load_complete_sequences(audit_dir: Path, dataset: str):
    audit = pd.read_csv(audit_dir / f"{dataset}_events_audit.tsv", sep="\t")
    trials = pd.read_csv(audit_dir / f"{dataset}_trial_sequence_candidate.tsv", sep="\t")
    if dataset == "pursue":
        good = audit[audit["candidate_task_sequence_complete"].astype(bool)]
        trials = trials[trials["subject"].isin(good["subject"])]
        trials = trials[~trials["candidate_initial_segment_event"].astype(bool)]
    else:
        good = audit[
            (audit["stimulus_rows"] == 200)
            & audit["all_first_digit_run_lengths_diagnostic"].map(_run_lengths_ok)
        ]
        trials = trials[trials["subject"].isin(good["subject"])]
    trials = trials.sort_values(["subject", "candidate_block_index_from_digit1_runs", "candidate_task_trial_index"])
    return good, trials


def build_predictions(trials):
    blocks, cat_blocks, nuisance_blocks, block_subjects = [], [], [], []
    for (subject, block), g in trials.groupby(["subject", "candidate_block_index_from_digit1_runs"], sort=False):
        if len(g) != 40:
            continue
        target = (g["diagonal_code_target_status"].astype(str).to_numpy() == "rare_target").astype(int)
        physical = g["code_digit_2"].astype(int).to_numpy() - 1
        binary = {
            "fixed_base_rate": fixed_base_rate(target, p1=0.2),
            "retrospective_global_shannon": retrospective_global_shannon_surprise(target, log_base=2.0),
            "inter_event_interval": inter_event_interval_surprise(target),
            "recent_window": recent_window(target, window=10, alpha=1.0, beta=4.0),
            "recursive_learning": recursive_learning(target, p1_init=0.2, learning_rate=0.1),
            "leaky_beta_predictive": leaky_beta_bernoulli(target, alpha_init=1.0, beta_init=4.0, leak=0.02),
            "leaky_beta_KL": leaky_beta_kl_surprise(target, alpha_init=1.0, beta_init=4.0, leak=0.02),
            "adaptive_shannon_w20": adaptive_shannon_surprise(target, window=20, alpha=1.0, beta=1.0, log_base=2.0),
            "beta_posterior_KL_flat_prior": beta_posterior_kl_surprise(target, alpha_init=1.0, beta_init=1.0),
            "changepoint_BoCPD_corrected": changepoint_predictive_surprise(target, hazard_rate=1/200)[0],
            "changepoint_released_code": released_changepoint_predictive_surprise(target, hazard_rate=1/200)[0],
        }
        categorical = {
            "fixed_uniform_surprise": fixed_uniform_surprise(physical, n_categories=5),
            "same_category_interval": same_category_interval(physical, n_categories=5),
            "immediate_repetition": immediate_repetition(physical, n_categories=5),
            "recent_window_categorical": recent_window_categorical(physical, n_categories=5, window=10, alpha=1.0),
            "recursive_categorical": recursive_categorical(physical, n_categories=5, learning_rate=0.1),
            "leaky_dirichlet_predictive": leaky_dirichlet_predictive(physical, n_categories=5, alpha_init=1.0, leak=0.02),
            "leaky_dirichlet_KL": leaky_dirichlet_kl(physical, n_categories=5, alpha_init=1.0, leak=0.02),
        }
        # Nuisance design: target status plus four physical-category indicators.
        # Columns are centered within block; the fifth physical category is reference.
        nuisance = np.column_stack([target] + [(physical == k).astype(float) for k in range(4)])
        nuisance -= nuisance.mean(axis=0, keepdims=True)
        blocks.append(np.column_stack([binary[k] for k in BINARY_NAMES]))
        cat_blocks.append(np.column_stack([categorical[k] for k in CATEGORICAL_NAMES]))
        nuisance_blocks.append(nuisance)
        block_subjects.append(subject)
    if not blocks:
        raise ValueError("No complete 5 x 40 sequences were found.")
    return np.stack(blocks), np.stack(cat_blocks), np.stack(nuisance_blocks), np.asarray(block_subjects)


def write_similarity(x, names, out, kind):
    flat = x.reshape(-1, x.shape[-1])
    df = pd.DataFrame(flat, columns=names)
    corr = df.corr(method="pearson")
    rows = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            rows.append({"model_a": a, "model_b": b, "pearson_r": corr.iloc[i, j],
                         "model_type": kind, "model_a_sd": float(df[a].std()),
                         "model_b_sd": float(df[b].std())})
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    return {k: float(v) for k, v in df.std().items()}


def adjusted_predictors(x, nuisance):
    m = x.reshape(-1, x.shape[-1])
    d = nuisance.reshape(-1, nuisance.shape[-1])
    coef = np.linalg.pinv(d) @ m
    residual = (m - d @ coef).reshape(x.shape)
    residual -= residual.mean(axis=1, keepdims=True)
    return residual


def write_adjusted_similarity(x, names, out, kind):
    flat = x.reshape(-1, x.shape[-1])
    df = pd.DataFrame(flat, columns=names)
    corr = df.corr(method="pearson")
    rows = []
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            rows.append({"model_a": a, "model_b": b, "partial_pearson_r": corr.iloc[i, j],
                         "model_type": kind, "unique_sd_a": float(df[a].std()),
                         "unique_sd_b": float(df[b].std())})
    pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    nonconstant = df.loc[:, df.std() > 1e-12]
    if nonconstant.shape[1] > 1:
        z = (nonconstant - nonconstant.mean()) / nonconstant.std(ddof=0)
        singular = np.linalg.svd(z.to_numpy(), compute_uv=False)
        condition = float(singular[0] / singular[-1])
    else:
        condition = None
    return {k: float(v) for k, v in df.std().items()}, condition


def simulate_recovery(x, nuisance, block_subjects, names, snrs, reps, seed):
    """Held-out recovery with target-status and physical-category nuisance effects."""
    n_blocks, n_trials, n_models = x.shape
    unique_subjects, subject_index = np.unique(block_subjects, return_inverse=True)
    split_rng = np.random.default_rng(seed)
    shuffled = unique_subjects.copy()
    split_rng.shuffle(shuffled)
    n_test = max(1, int(round(0.20 * len(shuffled))))
    test_subjects = set(shuffled[:n_test])
    test_mask = np.asarray([s in test_subjects for s in block_subjects])
    train_mask = ~test_mask
    p = nuisance.shape[-1]
    d_train = nuisance[train_mask].reshape(-1, p)
    d_test = nuisance[test_mask].reshape(-1, p)
    x_train = x[train_mask].reshape(-1, n_models)
    x_test = x[test_mask].reshape(-1, n_models)
    # Frisch-Waugh-Lovell residualization against nuisance predictors.
    nuisance_to_x = np.linalg.pinv(d_train) @ x_train
    xr_train = x_train - d_train @ nuisance_to_x
    xr_test = x_test - d_test @ nuisance_to_x
    denominators = (xr_train ** 2).sum(axis=0)
    nuisance_pinv = np.linalg.pinv(d_train)
    rows = []
    for snr_i, snr in enumerate(snrs):
        confusion = np.zeros((n_models, n_models), dtype=int)
        rng = np.random.default_rng(seed + snr_i)
        for true_i in range(n_models):
            for _ in range(reps):
                subject_slopes = rng.normal(1.0, 0.20, len(unique_subjects))
                slopes = subject_slopes[subject_index]
                nuisance_effects = rng.normal(0.0, 0.20, p)
                eps = rng.normal(size=(n_blocks, n_trials))
                noise = np.empty_like(eps)
                noise[:, 0] = eps[:, 0]
                rho = 0.30
                for t in range(1, n_trials):
                    noise[:, t] = rho * noise[:, t-1] + np.sqrt(1-rho**2) * eps[:, t]
                y = np.einsum("btp,p->bt", nuisance, nuisance_effects)
                y += slopes[:, None] * x[:, :, true_i] + noise / snr
                y -= y.mean(axis=1, keepdims=True)
                y_train = y[train_mask].reshape(-1)
                y_test = y[test_mask].reshape(-1)
                nuisance_y = nuisance_pinv @ y_train
                yr_train = y_train - d_train @ nuisance_y
                yr_test = y_test - d_test @ nuisance_y
                betas = (xr_train * yr_train[:, None]).sum(axis=0) / denominators
                mse = ((yr_test[:, None] - xr_test * betas[None, :]) ** 2).mean(axis=0)
                confusion[true_i, int(np.argmin(mse))] += 1
        for i, true_name in enumerate(names):
            for j, pred_name in enumerate(names):
                rows.append({
                    "snr_signal_to_noise": snr, "true_model": true_name,
                    "selected_model": pred_name, "count": int(confusion[i, j]),
                    "proportion_within_true_model": float(confusion[i, j] / reps),
                    "simulations_per_true_model": reps,
                    "n_subjects": len(unique_subjects),
                    "n_test_subjects": len(test_subjects),
                    "n_test_blocks": int(test_mask.sum()),
                    "chance_level": 1 / n_models,
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", type=Path, required=True)
    ap.add_argument("--dataset", choices=("pursue", "erp_core"), required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--snr", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    complete, trials = load_complete_sequences(args.audit_dir, args.dataset)
    binary, categorical, nuisance, subjects = build_predictions(trials)
    binary_raw_sd = write_similarity(binary, BINARY_NAMES, args.output_dir / "binary_target_model_similarity.tsv", "target_status")
    categorical_raw_sd = write_similarity(categorical, CATEGORICAL_NAMES, args.output_dir / "categorical_stimulus_model_similarity.tsv", "physical_stimulus")
    binary_unique = adjusted_predictors(binary, nuisance)
    categorical_unique = adjusted_predictors(categorical, nuisance)
    binary_unique_sd, binary_condition = write_adjusted_similarity(
        binary_unique, BINARY_NAMES, args.output_dir / "binary_target_adjusted_similarity.tsv", "target_status_adjusted_for_target_and_physical_category")
    categorical_unique_sd, categorical_condition = write_adjusted_similarity(
        categorical_unique, CATEGORICAL_NAMES, args.output_dir / "categorical_stimulus_adjusted_similarity.tsv", "physical_stimulus_adjusted_for_target_and_physical_category")
    recovery_indices = [BINARY_NAMES.index(n) for n in RECOVERY_NAMES]
    recovery_x = binary_unique[:, :, recovery_indices]
    recovery_x_sd = recovery_x.std(axis=1, keepdims=True)
    recovery_x = recovery_x / np.where(recovery_x_sd < 1e-12, 1.0, recovery_x_sd)
    recovery = simulate_recovery(recovery_x, nuisance, subjects, RECOVERY_NAMES, args.snr, args.reps, args.seed)
    pd.DataFrame(recovery).to_csv(args.output_dir / "binary_target_recovery_confusion.tsv", sep="\t", index=False)
    summary = {
        "dataset": args.dataset, "n_complete_subjects": int(complete.shape[0]),
        "n_complete_blocks": int(binary.shape[0]), "trials_per_block": 40,
        "n_target_status_trials": int(binary.shape[0] * 40),
        "n_physical_stimulus_trials": int(categorical.shape[0] * 40),
        "binary_target_models": BINARY_NAMES, "categorical_stimulus_models": CATEGORICAL_NAMES,
        "binary_model_raw_sd": binary_raw_sd,
        "binary_model_unique_sd_after_nuisance": binary_unique_sd,
        "binary_model_unique_condition_number": binary_condition,
        "categorical_model_raw_sd": categorical_raw_sd,
        "categorical_model_unique_sd_after_nuisance": categorical_unique_sd,
        "categorical_model_unique_condition_number": categorical_condition,
        "nuisance_covariates": ["target_status", "physical_category_1_to_4_dummies"],
        "fixed_base_rate_unique_sd": binary_unique_sd["fixed_base_rate"],
        "retrospective_global_shannon_unique_sd": binary_unique_sd["retrospective_global_shannon"],
        "recovery_models": RECOVERY_NAMES,
        "simulation": {
            "repetitions_per_true_model_per_snr": args.reps, "snr_grid": args.snr,
            "held_out_subject_fraction": 0.20, "noise_model": "AR(1), rho=0.30",
            "subject_random_slope": "Normal(mean=1.0, sd=0.20)",
            "nuisance": "target status and physical-stimulus category effects included in the generator and partialled out in model fitting",
            "noise_sd": "1 / SNR",
            "interpretation": "Synthetic sequence-only recovery with nuisance adjustment; SNR values are illustrative and are not calibrated to empirical EEG residuals.",
        },
        "caveats": [
            "The initial PURSUE segment (1-10 events) is excluded as a candidate familiarization segment inferred from sequence structure; this is not a protocol-confirmed exclusion.",
            "Target-status models and physical-stimulus models answer different questions and must not be conflated.",
            "Fixed base-rate surprise is a deterministic function of target status and has zero unique variance after target-status nuisance adjustment.",
            "The preprint benchmark's static Shannon estimate uses the full sequence and is retrospective; the causal fixed design probability is used here instead.",
            "The preprint's released change-point implementation is retained as a reproduction comparator; its reset update makes posterior change probability equal the fixed hazard. A corrected BOCPD update is also included.",
            "The preprint's adaptive Shannon w20 and Beta(1,1) posterior-KL estimators are included as explicit benchmark comparators.",
            "No EEG outcomes are used in this analysis.",
        ],
    }
    (args.output_dir / "sequence_identifiability_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{args.dataset}: {len(complete)} complete subjects, {len(binary)} blocks; nuisance-adjusted sequence recovery complete")


if __name__ == "__main__":
    main()
