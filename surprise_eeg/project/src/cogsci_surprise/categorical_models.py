"""Categorical physical-stimulus surprise and repetition baselines."""
from __future__ import annotations
import numpy as np


def _categorical(x, n_categories):
    x = np.asarray(x, dtype=int)
    if x.ndim != 1 or n_categories < 2 or not np.isin(x, np.arange(n_categories)).all():
        raise ValueError("x must be a 1D integer sequence in 0..n_categories-1")
    return x


def fixed_uniform_surprise(x, n_categories=5):
    x = _categorical(x, n_categories)
    return np.full(len(x), np.log(n_categories), dtype=float)


def same_category_interval(x, n_categories=5):
    x = _categorical(x, n_categories)
    last = np.full(n_categories, -1, dtype=int)
    out = np.empty(len(x), dtype=float)
    for t, category in enumerate(x):
        elapsed = max(0, t - last[category] - 1)
        out[t] = np.log1p(elapsed)
        last[category] = t
    return out


def immediate_repetition(x, n_categories=5):
    x = _categorical(x, n_categories)
    out = np.zeros(len(x), dtype=float)
    if len(x) > 1:
        out[1:] = (x[1:] == x[:-1]).astype(float)
    return out


def recent_window_categorical(x, n_categories=5, window=10, alpha=1.0):
    x = _categorical(x, n_categories)
    if window < 1 or alpha <= 0:
        raise ValueError("window and alpha must be positive")
    out = np.empty(len(x), dtype=float)
    for t, category in enumerate(x):
        history = x[max(0, t-window):t]
        counts = np.bincount(history, minlength=n_categories)
        probability = (counts[category] + alpha) / (len(history) + n_categories * alpha)
        out[t] = -np.log(probability)
    return out


def recursive_categorical(x, n_categories=5, learning_rate=0.1):
    x = _categorical(x, n_categories)
    if not 0 < learning_rate <= 1:
        raise ValueError("learning_rate must be in (0,1]")
    probabilities = np.full(n_categories, 1 / n_categories, dtype=float)
    out = np.empty(len(x), dtype=float)
    for t, category in enumerate(x):
        out[t] = -np.log(probabilities[category])
        probabilities *= 1 - learning_rate
        probabilities[category] += learning_rate
    return out


def leaky_dirichlet_predictive(x, n_categories=5, alpha_init=1.0, leak=0.02):
    x = _categorical(x, n_categories)
    if alpha_init <= 0 or not 0 <= leak <= 1:
        raise ValueError("alpha_init must be positive and leak in [0,1]")
    alpha = np.full(n_categories, alpha_init, dtype=float)
    out = np.empty(len(x), dtype=float)
    for t, category in enumerate(x):
        alpha = alpha_init + (1 - leak) * (alpha - alpha_init)
        out[t] = -np.log(alpha[category] / alpha.sum())
        alpha[category] += 1
    return out


def leaky_dirichlet_kl(x, n_categories=5, alpha_init=1.0, leak=0.02):
    """KL(Dirichlet posterior || prior) information gain per stimulus."""
    from scipy.special import digamma, gammaln

    x = _categorical(x, n_categories)
    if alpha_init <= 0 or not 0 <= leak <= 1:
        raise ValueError("alpha_init must be positive and leak in [0,1]")
    alpha = np.full(n_categories, alpha_init, dtype=float)
    out = np.empty(len(x), dtype=float)
    for t, category in enumerate(x):
        alpha = alpha_init + (1 - leak) * (alpha - alpha_init)
        posterior = alpha.copy()
        posterior[category] += 1
        a0, p0 = alpha.sum(), posterior.sum()
        out[t] = (
            gammaln(p0) - gammaln(posterior).sum()
            - gammaln(a0) + gammaln(alpha).sum()
            + np.sum((posterior - alpha) * (digamma(posterior) - digamma(p0)))
        )
        alpha = posterior
    return out
