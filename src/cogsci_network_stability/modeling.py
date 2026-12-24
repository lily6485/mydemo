"""Subject-grouped nested CV and paired bootstrap for the primary prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def validate_confirmatory_feature_provenance(frame: pd.DataFrame) -> None:
    """Block confirmatory CV while the model uses one precomputed feature table.

    A provenance label alone cannot prove fold-local template fitting. The
    present runner consumes a single subject-level feature table created
    before outer CV, so it cannot yet regenerate spatial templates per fold.
    This gate intentionally remains closed until the extraction and modeling
    stages are integrated into the outer-fold loop.
    """
    column = "spatial_template_scope"
    if column not in frame.columns:
        raise ValueError(
            "Confirmatory model blocked: feature table lacks spatial_template_scope. "
            "The template must be learned from outer-training participants only."
        )
    values = set(frame[column].dropna().astype(str).unique())
    if values != {"outer_training_fold"} or frame[column].isna().any():
        raise ValueError(
            "Confirmatory model blocked: spatial_template_scope must be exactly "
            "'outer_training_fold' for every feature row; observed "
            f"{sorted(values)}. The all-participant metadata template is development-only."
        )
    raise ValueError(
        "Confirmatory model blocked: the current runner consumes one precomputed feature table "
        "and does not regenerate network features inside each outer training fold. A provenance "
        "label alone is insufficient. Use the provisional flag only for exploratory analysis."
    )


def paired_split_half_reliability(
    frame: pd.DataFrame,
    value_col: str,
    n_boot: int = 2000,
    seed: int = 20271223,
) -> dict[str, dict[str, float | int | None]]:
    """Estimate A/B split-half consistency across participants per split scheme.

    The unit resampled is the participant. Both half estimates for a participant
    are kept together; the two reciprocal prediction rows are not treated as
    independent observations.
    """
    required = {"participant_id", "split_scheme", "source_half", value_col}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Reliability input missing columns: {sorted(missing)}")

    duplicate_key = ["participant_id", "split_scheme", "source_half"]
    if frame.duplicated(duplicate_key).any():
        duplicates = frame.loc[
            frame.duplicated(duplicate_key, keep=False), duplicate_key
        ].drop_duplicates().to_dict("records")
        raise ValueError(
            "Reliability input must have exactly one row per participant/split_scheme/source_half; "
            f"duplicates include {duplicates[:5]}"
        )
    unexpected_halves = set(frame["source_half"].dropna().astype(str)) - {"A", "B"}
    if unexpected_halves:
        raise ValueError(f"Unexpected source_half labels: {sorted(unexpected_halves)}")

    results: dict[str, dict[str, float | int | None]] = {}
    for scheme, part in frame.groupby("split_scheme", sort=True):
        wide = part.pivot(
            index="participant_id", columns="source_half", values=value_col
        )
        if not {"A", "B"}.issubset(wide.columns):
            results[str(scheme)] = {
                "n_participants": int(0), "pearson_r": None, "ci95": [None, None],
                "n_boot_valid": 0,
            }
            continue
        paired = wide[["A", "B"]].dropna().to_numpy(dtype=float)
        n = len(paired)
        if n < 4 or np.std(paired[:, 0]) == 0 or np.std(paired[:, 1]) == 0:
            results[str(scheme)] = {
                "n_participants": int(n), "pearson_r": None, "ci95": [None, None],
                "n_boot_valid": 0,
            }
            continue
        point = float(np.corrcoef(paired[:, 0], paired[:, 1])[0, 1])
        rng = np.random.default_rng(seed + sum(ord(ch) for ch in str(scheme)) + sum(ord(ch) for ch in value_col))
        boot: list[float] = []
        for _ in range(n_boot):
            sampled = paired[rng.integers(0, n, size=n)]
            if np.std(sampled[:, 0]) == 0 or np.std(sampled[:, 1]) == 0:
                continue
            boot.append(float(np.corrcoef(sampled[:, 0], sampled[:, 1])[0, 1]))
        ci = np.quantile(boot, [0.025, 0.975]).tolist() if len(boot) >= 0.9 * n_boot else [None, None]
        results[str(scheme)] = {
            "n_participants": int(n),
            "pearson_r": point,
            "ci95": [float(ci[0]) if ci[0] is not None else None, float(ci[1]) if ci[1] is not None else None],
            "n_boot_valid": int(len(boot)),
        }
    return results


def _nested_oof(
    frame: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    group_col: str,
    outer_folds: int = 5,
    inner_folds: int = 4,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> np.ndarray:
    required = [outcome, group_col, *predictors]
    data = frame[required].dropna().copy()
    if len(data) != len(frame):
        raise ValueError("Missing model values; resolve missingness before CV")
    groups = data[group_col].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < max(outer_folds, inner_folds) + 1:
        raise ValueError("Too few independent participants for nested grouped CV")

    x = data[predictors].to_numpy(dtype=float)
    y = data[outcome].to_numpy(dtype=float)
    prediction = np.full(len(data), np.nan)
    outer = GroupKFold(n_splits=outer_folds)
    for train_idx, test_idx in outer.split(x, y, groups):
        inner_groups = groups[train_idx]
        inner = GroupKFold(n_splits=inner_folds)
        pipeline = Pipeline([("scale", StandardScaler()), ("ridge", Ridge())])
        search = GridSearchCV(
            pipeline,
            {"ridge__alpha": list(alphas)},
            cv=inner,
            scoring="r2",
            n_jobs=1,
            refit=True,
        )
        search.fit(x[train_idx], y[train_idx], groups=inner_groups)
        prediction[test_idx] = search.predict(x[test_idx])
    if not np.isfinite(prediction).all():
        raise RuntimeError("Some participants did not receive an out-of-fold prediction")
    return prediction


def paired_delta_r2(
    frame: pd.DataFrame,
    outcome: str,
    baseline_predictors: list[str],
    augmented_predictors: list[str],
    group_col: str = "participant_id",
    outer_folds: int = 5,
    inner_folds: int = 4,
) -> dict[str, object]:
    """Compare models on identical subject-grouped outer-fold test rows."""
    base_pred = _nested_oof(
        frame, outcome, baseline_predictors, group_col, outer_folds, inner_folds
    )
    aug_pred = _nested_oof(
        frame, outcome, augmented_predictors, group_col, outer_folds, inner_folds
    )
    y = frame[outcome].to_numpy(dtype=float)
    return {
        "r2_baseline": float(r2_score(y, base_pred)),
        "r2_augmented": float(r2_score(y, aug_pred)),
        "delta_r2": float(r2_score(y, aug_pred) - r2_score(y, base_pred)),
        "baseline_oof": base_pred,
        "augmented_oof": aug_pred,
    }


def bootstrap_delta_r2(
    y: np.ndarray,
    pred_base: np.ndarray,
    pred_augmented: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20271223,
) -> tuple[float, float, float]:
    """Participant-cluster bootstrap CI for paired out-of-fold delta R-squared."""
    from sklearn.metrics import r2_score

    y = np.asarray(y, dtype=float)
    pred_base = np.asarray(pred_base, dtype=float)
    pred_augmented = np.asarray(pred_augmented, dtype=float)
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(r2_score(y[idx], pred_augmented[idx]) - r2_score(y[idx], pred_base[idx]))
    if len(deltas) < n_boot * 0.9:
        raise RuntimeError("Too many degenerate bootstrap samples")
    point = r2_score(y, pred_augmented) - r2_score(y, pred_base)
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return float(point), float(lo), float(hi)
