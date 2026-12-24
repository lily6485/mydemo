"""Fold-local nested prediction using features extracted inside each outer fold.

All scaling and Ridge hyperparameter selection are fit on outer-training
participants only. Test rows are predicted once and retained with provenance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def run_fold_local_nested_prediction(
    fold_feature_tables: dict[int, pd.DataFrame],
    *,
    outcome: str = "target_recall_rate",
    baseline_predictors: tuple[str, ...] = (
        "theta_power_db", "bad_channel_count", "valid_epoch_count",
        "resting_signal_quality",
    ),
    augmented_predictors: tuple[str, ...] = (
        "theta_power_db", "bad_channel_count", "valid_epoch_count",
        "resting_signal_quality", "memory_network_stability_fisher_z",
    ),
    group_col: str = "participant_id",
    inner_folds: int = 4,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> pd.DataFrame:
    """Return paired held-out predictions; reject incomplete/contaminated folds."""
    required = {outcome, group_col, "outer_role", "outer_fold_id", *baseline_predictors, *augmented_predictors}
    predictions: list[pd.DataFrame] = []
    for fold_id in sorted(fold_feature_tables):
        frame = fold_feature_tables[fold_id].copy()
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Fold {fold_id} missing model columns: {sorted(missing)}")
        if frame["outer_fold_id"].nunique() != 1 or int(frame["outer_fold_id"].iloc[0]) != int(fold_id):
            raise ValueError(f"Fold {fold_id}: inconsistent outer_fold_id")
        if frame[list(required)].isna().any().any():
            bad = frame[list(required)].columns[frame[list(required)].isna().any()].tolist()
            raise ValueError(f"Fold {fold_id}: missing model values in {bad}")
        train = frame.loc[frame.outer_role == "training"].copy()
        test = frame.loc[frame.outer_role == "heldout"].copy()
        train_groups = train[group_col].astype(str).to_numpy()
        test_groups = test[group_col].astype(str).to_numpy()
        if not len(test) or set(train_groups).intersection(test_groups):
            raise ValueError(f"Fold {fold_id}: empty held-out rows or participant overlap")
        n_groups = len(np.unique(train_groups))
        if n_groups < inner_folds + 1:
            raise ValueError(f"Fold {fold_id}: need at least {inner_folds + 1} training participants")
        splits = list(GroupKFold(n_splits=inner_folds).split(
            np.zeros(len(train)), train[outcome].to_numpy(), train_groups
        ))
        y_train = train[outcome].to_numpy(dtype=float)
        y_test = test[outcome].to_numpy(dtype=float)
        keep_cols = [group_col, outcome, "outer_fold_id", "outer_role"]
        keep_cols.extend(c for c in ("split_scheme", "source_half", "target_half") if c in test.columns)
        fold_out = test[keep_cols].copy()
        if {"source_half", "target_half"}.issubset(fold_out.columns):
            fold_out["prediction_direction"] = (
                fold_out["source_half"].astype(str) + "->" +
                fold_out["target_half"].astype(str)
            )
        for label, predictors in (
            ("baseline", baseline_predictors),
            ("augmented", augmented_predictors),
        ):
            pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
            search = GridSearchCV(
                pipe, {"ridge__alpha": list(alphas)}, cv=splits,
                scoring="r2", n_jobs=1, refit=True,
            )
            search.fit(train[list(predictors)].to_numpy(dtype=float), y_train)
            fold_out[f"prediction_{label}"] = search.predict(test[list(predictors)].to_numpy(dtype=float))
            fold_out[f"alpha_{label}"] = float(search.best_params_["ridge__alpha"])
        fold_out["baseline_error"] = (
            fold_out[outcome].to_numpy(dtype=float) -
            fold_out["prediction_baseline"].to_numpy(dtype=float)
        )
        fold_out["augmented_error"] = (
            fold_out[outcome].to_numpy(dtype=float) -
            fold_out["prediction_augmented"].to_numpy(dtype=float)
        )
        predictions.append(fold_out)

    if not predictions:
        raise ValueError("No outer-fold feature tables supplied")
    result = pd.concat(predictions, ignore_index=True)
    row_key = [group_col, "outer_fold_id"]
    row_key.extend(c for c in ("split_scheme", "source_half", "target_half") if c in result.columns)
    if result.duplicated(row_key).any():
        raise ValueError("Duplicate held-out prediction rows detected")
    return result


def summarize_paired_delta_r2(predictions: pd.DataFrame, outcome: str = "target_recall_rate") -> dict[str, float | int]:
    """Summarize paired OOF predictions over exactly the same held-out rows."""
    required = {outcome, "prediction_baseline", "prediction_augmented", "participant_id"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table missing columns: {sorted(missing)}")
    if predictions[list(required)].isna().any().any():
        raise ValueError("Prediction table contains missing values")
    y = predictions[outcome].to_numpy(dtype=float)
    base = predictions["prediction_baseline"].to_numpy(dtype=float)
    aug = predictions["prediction_augmented"].to_numpy(dtype=float)
    return {
        "n_rows": int(len(predictions)),
        "n_participants": int(predictions.participant_id.nunique()),
        "r2_baseline": float(r2_score(y, base)),
        "r2_augmented": float(r2_score(y, aug)),
        "delta_r2": float(r2_score(y, aug) - r2_score(y, base)),
    }



def _validate_reciprocal_predictions(
    predictions: pd.DataFrame,
    *,
    outcome: str,
    group_col: str,
) -> pd.DataFrame:
    required = {
        group_col, outcome, "split_scheme", "source_half", "target_half",
        "outer_fold_id", "prediction_baseline", "prediction_augmented",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table missing reciprocal-direction columns: {sorted(missing)}")
    if predictions[list(required)].isna().any().any():
        raise ValueError("Reciprocal-direction prediction table contains missing values")
    frame = predictions.copy()
    frame[group_col] = frame[group_col].astype(str)
    frame["split_scheme"] = frame["split_scheme"].astype(str)
    frame["source_half"] = frame["source_half"].astype(str)
    frame["target_half"] = frame["target_half"].astype(str)
    if not set(zip(frame.source_half, frame.target_half)).issubset({("A", "B"), ("B", "A")}):
        raise ValueError("Expected only reciprocal A->B and B->A directions")
    key = [group_col, "split_scheme", "source_half", "target_half"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate participant/split/direction prediction rows detected")
    for (scheme, participant), group in frame.groupby(["split_scheme", group_col], sort=True):
        pairs = set(zip(group.source_half, group.target_half))
        if pairs != {("A", "B"), ("B", "A")} or len(group) != 2:
            raise ValueError(
                f"Split scheme {scheme}, participant {participant}: "
                "expected exactly two reciprocal A->B and B->A rows"
            )
        if group.outer_fold_id.nunique() != 1:
            raise ValueError(
                f"Split scheme {scheme}, participant {participant}: outer fold mismatch"
            )
    return frame


def summarize_reciprocal_direction_delta_r2(
    predictions: pd.DataFrame,
    *,
    outcome: str = "target_recall_rate",
    group_col: str = "participant_id",
) -> pd.DataFrame:
    """Average paired ΔR² across A→B and B→A within each block-split scheme.

    This implements the blueprint's reciprocal-half averaging explicitly.
    The two directions are scored separately on the same held-out participants;
    their ΔR² values are then averaged with equal direction weight. Split
    schemes remain separate rather than being silently pooled.
    """
    frame = _validate_reciprocal_predictions(
        predictions, outcome=outcome, group_col=group_col
    )
    records: list[dict[str, object]] = []
    for scheme, subset in frame.groupby("split_scheme", sort=True):
        directional: dict[str, dict[str, float]] = {}
        for (source, target), part in subset.groupby(["source_half", "target_half"], sort=True):
            y = part[outcome].to_numpy(dtype=float)
            if np.unique(y).size < 2:
                raise ValueError(
                    f"Split scheme {scheme}, direction {source}->{target}: "
                    "recall outcome has zero variance"
                )
            base = r2_score(y, part["prediction_baseline"].to_numpy(dtype=float))
            augmented = r2_score(
                y, part["prediction_augmented"].to_numpy(dtype=float)
            )
            directional[f"{source}->{target}"] = {
                "r2_baseline": float(base),
                "r2_augmented": float(augmented),
                "delta_r2": float(augmented - base),
            }
        if set(directional) != {"A->B", "B->A"}:
            raise ValueError(f"Split scheme {scheme}: reciprocal directions are incomplete")
        records.append({
            "split_scheme": str(scheme),
            "n_participants": int(subset[group_col].nunique()),
            "n_direction_rows": int(len(subset)),
            "r2_baseline": float(np.mean([x["r2_baseline"] for x in directional.values()])),
            "r2_augmented": float(np.mean([x["r2_augmented"] for x in directional.values()])),
            "delta_r2": float(np.mean([x["delta_r2"] for x in directional.values()])),
            "delta_r2_A_to_B": directional["A->B"]["delta_r2"],
            "delta_r2_B_to_A": directional["B->A"]["delta_r2"],
            "direction_aggregation": "unweighted_mean_of_reciprocal_A_to_B_and_B_to_A_delta_R2",
        })
    return pd.DataFrame.from_records(records)


def bootstrap_reciprocal_direction_delta_r2(
    predictions: pd.DataFrame,
    *,
    outcome: str = "target_recall_rate",
    group_col: str = "participant_id",
    n_boot: int = 2000,
    seed: int = 20271223,
) -> pd.DataFrame:
    """Participant-cluster CI for equal-weighted reciprocal-direction ΔR².

    Each sampled participant carries both reciprocal directions together.
    The input is converted once into aligned per-direction NumPy arrays; each
    bootstrap draw then resamples participant indices without repeatedly
    concatenating pandas frames. The statistical resampling unit and estimator
    are unchanged.
    """
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100 for a percentile interval")
    frame = _validate_reciprocal_predictions(
        predictions, outcome=outcome, group_col=group_col
    )
    records: list[dict[str, object]] = []
    for scheme_index, (scheme, subset) in enumerate(
        frame.groupby("split_scheme", sort=True)
    ):
        participants = np.asarray(sorted(subset[group_col].unique()), dtype=object)
        if len(participants) < 3:
            raise ValueError(
                f"Split scheme {scheme}: at least three participants are required"
            )

        direction_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for source, target in (("A", "B"), ("B", "A")):
            part = subset.loc[
                (subset.source_half == source)
                & (subset.target_half == target)
            ].set_index(group_col)
            if set(part.index.astype(str)) != set(participants) or part.index.duplicated().any():
                raise ValueError(
                    f"Split scheme {scheme}: incomplete participant coverage in {source}->{target}"
                )
            part = part.loc[participants]
            direction_arrays[f"{source}->{target}"] = (
                part[outcome].to_numpy(dtype=float),
                part["prediction_baseline"].to_numpy(dtype=float),
                part["prediction_augmented"].to_numpy(dtype=float),
            )

        def direction_delta(
            arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
            indices: np.ndarray,
        ) -> float:
            y_values, baseline_values, augmented_values = arrays
            y = y_values[indices]
            if np.unique(y).size < 2:
                return float("nan")
            baseline_r2 = r2_score(y, baseline_values[indices])
            augmented_r2 = r2_score(y, augmented_values[indices])
            return float(augmented_r2 - baseline_r2)

        def estimate(indices: np.ndarray) -> float:
            deltas = [
                direction_delta(direction_arrays["A->B"], indices),
                direction_delta(direction_arrays["B->A"], indices),
            ]
            if not np.isfinite(deltas).all():
                return float("nan")
            return float(np.mean(deltas))

        all_indices = np.arange(len(participants), dtype=int)
        point = estimate(all_indices)
        rng = np.random.default_rng(seed + scheme_index)
        draws = []
        for _ in range(n_boot):
            sampled_indices = rng.integers(0, len(participants), size=len(participants))
            value = estimate(sampled_indices)
            if np.isfinite(value):
                draws.append(value)
        if len(draws) < int(n_boot * 0.9):
            raise RuntimeError(
                f"Split scheme {scheme}: too many degenerate participant-bootstrap samples"
            )
        low, high = np.quantile(np.asarray(draws), [0.025, 0.975])
        records.append({
            "split_scheme": str(scheme),
            "n_participants": int(len(participants)),
            "n_boot_valid": int(len(draws)),
            "n_boot_requested": int(n_boot),
            "delta_r2": float(point),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "bootstrap_seed": int(seed + scheme_index),
            "bootstrap_unit": "participant; reciprocal directions kept together",
            "direction_aggregation": "unweighted_mean_of_reciprocal_A_to_B_and_B_to_A_delta_R2",
        })
    return pd.DataFrame.from_records(records)


def run_passive_control_nested_prediction(
    fold_feature_tables: dict[int, pd.DataFrame],
    *,
    passive_predictor: str = "passive_network_stability_fisher_z",
    **kwargs,
) -> pd.DataFrame:
    """Run the same nested QC-baseline comparison with passive-listening stability.

    The passive feature must have been extracted with the same fold-local
    channel/edge basis and must be present in every fold table.
    """
    baseline = tuple(kwargs.pop("baseline_predictors", (
        "theta_power_db", "bad_channel_count", "valid_epoch_count",
        "resting_signal_quality",
    )))
    return run_fold_local_nested_prediction(
        fold_feature_tables,
        baseline_predictors=baseline,
        augmented_predictors=(*baseline, passive_predictor),
        **kwargs,
    )


def bootstrap_paired_delta_r2(
    predictions: pd.DataFrame,
    *,
    outcome: str = "target_recall_rate",
    group_col: str = "participant_id",
    n_boot: int = 2000,
    seed: int = 20271223,
) -> dict[str, float | int]:
    """Participant-cluster percentile CI for paired OOF delta R².

    All rows belonging to a sampled participant travel together, preserving
    within-participant split-half/repeated-measure structure. The two models
    are evaluated on exactly the same bootstrap rows.
    """
    required = {outcome, group_col, "prediction_baseline", "prediction_augmented"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table missing columns: {sorted(missing)}")
    if predictions[list(required)].isna().any().any():
        raise ValueError("Prediction table contains missing values")
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100 for a percentile interval")
    groups = predictions[group_col].astype(str).to_numpy()
    unique = np.unique(groups)
    if len(unique) < 3:
        raise ValueError("At least three participants are required for cluster bootstrap")
    y = predictions[outcome].to_numpy(dtype=float)
    base = predictions["prediction_baseline"].to_numpy(dtype=float)
    aug = predictions["prediction_augmented"].to_numpy(dtype=float)

    def delta(indices: np.ndarray) -> float:
        if np.unique(y[indices]).size < 2:
            return float("nan")
        return float(
            r2_score(y[indices], aug[indices]) -
            r2_score(y[indices], base[indices])
        )

    all_idx = np.arange(len(predictions))
    point = delta(all_idx)
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    cluster_rows = {group: np.flatnonzero(groups == group) for group in unique}
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([cluster_rows[group] for group in sampled])
        value = delta(idx)
        if np.isfinite(value):
            draws.append(value)
    if len(draws) < int(n_boot * 0.9):
        raise RuntimeError("Too many degenerate participant-bootstrap samples")
    lo, hi = np.quantile(np.asarray(draws), [0.025, 0.975])
    return {
        "n_participants": int(len(unique)),
        "n_boot_valid": int(len(draws)),
        "n_boot_requested": int(n_boot),
        "delta_r2": float(point),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "bootstrap_seed": int(seed),
    }


def summarize_split_half_reliability(
    fold_feature_tables: dict[int, pd.DataFrame],
    *,
    participant_col: str = "participant_id",
    n_boot: int = 2000,
    seed: int = 20271223,
) -> pd.DataFrame:
    """Estimate cross-participant A/B split-half consistency from OOF rows only.

    For each outer fold, only participants marked heldout are retained.
    Each participant contributes exactly one outer-fold estimate. Within each
    split scheme, A-to-B and B-to-A rows provide the two half-specific
    stability estimates. Pearson r and its participant-bootstrap percentile
    interval are reported for memory and passive-listening networks.
    """
    required = {
        participant_col, "outer_fold_id", "outer_role", "split_scheme",
        "source_half", "target_half",
        "memory_network_stability_fisher_z",
        "passive_network_stability_fisher_z",
    }
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100 for a percentile interval")
    heldout_tables = []
    for fold_id in sorted(fold_feature_tables):
        frame = fold_feature_tables[fold_id].copy()
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Fold {fold_id} missing reliability columns: {sorted(missing)}")
        if frame["outer_fold_id"].nunique() != 1 or int(frame["outer_fold_id"].iloc[0]) != int(fold_id):
            raise ValueError(f"Fold {fold_id}: inconsistent outer_fold_id")
        heldout = frame.loc[frame["outer_role"].astype(str) == "heldout"].copy()
        if not heldout.empty:
            heldout_tables.append(heldout)
    if not heldout_tables:
        raise ValueError("No held-out rows available for split-half reliability")
    heldout = pd.concat(heldout_tables, ignore_index=True)
    if heldout[list(required)].isna().any().any():
        raise ValueError("Held-out reliability rows contain missing values")
    heldout[participant_col] = heldout[participant_col].astype(str)
    fold_counts = heldout.groupby(participant_col)["outer_fold_id"].nunique()
    if not (fold_counts == 1).all():
        raise ValueError("Each participant must contribute held-out rows from exactly one outer fold")

    metrics = (
        ("memory", "memory_network_stability_fisher_z"),
        ("passive", "passive_network_stability_fisher_z"),
    )
    records: list[dict[str, object]] = []
    seed_offset = 0
    expected_participants = set(heldout[participant_col].astype(str))
    for scheme in sorted(heldout["split_scheme"].astype(str).unique()):
        subset = heldout.loc[heldout["split_scheme"].astype(str) == scheme].copy()
        if set(subset[participant_col].astype(str)) != expected_participants:
            raise ValueError(f"Split scheme {scheme}: participant coverage differs across schemes")
        counts = subset.groupby(participant_col).size()
        if not (counts == 2).all():
            raise ValueError(f"Split scheme {scheme}: each held-out participant must have two reciprocal rows")
        for participant, group in subset.groupby(participant_col):
            pairs = set(zip(group["source_half"].astype(str), group["target_half"].astype(str)))
            if pairs != {("A", "B"), ("B", "A")}:
                raise ValueError(f"Split scheme {scheme}, participant {participant}: missing reciprocal A/B rows")
        for label, column in metrics:
            wide = subset.pivot(
                index=participant_col, columns="source_half", values=column
            ).sort_index()
            if not {"A", "B"}.issubset(wide.columns) or wide[["A", "B"]].isna().any().any():
                raise ValueError(f"Split scheme {scheme}: incomplete A/B {label} stability pairs")
            x = wide["A"].to_numpy(dtype=float)
            y = wide["B"].to_numpy(dtype=float)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Split scheme {scheme}: non-finite {label} stability values")
            if len(x) < 3:
                raise ValueError("At least three held-out participants are required for reliability")
            if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
                raise ValueError(f"Split scheme {scheme}: {label} half estimates have zero variance")
            point = float(np.corrcoef(x, y)[0, 1])
            rng = np.random.default_rng(seed + seed_offset)
            seed_offset += 1
            draws = []
            for _ in range(n_boot):
                idx = rng.integers(0, len(x), size=len(x))
                xb, yb = x[idx], y[idx]
                if np.std(xb) <= 1e-12 or np.std(yb) <= 1e-12:
                    continue
                draws.append(float(np.corrcoef(xb, yb)[0, 1]))
            if len(draws) < int(n_boot * 0.9):
                raise RuntimeError(
                    f"Split scheme {scheme}: too many degenerate {label} bootstrap samples"
                )
            lo, hi = np.quantile(np.asarray(draws), [0.025, 0.975])
            records.append({
                "split_scheme": scheme,
                "network_condition": label,
                "n_participants": int(len(x)),
                "pearson_r": point,
                "ci95_low": float(lo),
                "ci95_high": float(hi),
                "n_boot_valid": int(len(draws)),
                "n_boot_requested": int(n_boot),
                "bootstrap_seed": int(seed + seed_offset - 1),
                "outer_rows_used": "heldout_only",
            })
    return pd.DataFrame.from_records(records)
