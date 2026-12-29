"""Candidate trial-wise surprise models; predictors use past trials only."""
from __future__ import annotations
import numpy as np


def _binary(x):
    x = np.asarray(x, dtype=int)
    if x.ndim != 1 or not np.isin(x, [0, 1]).all():
        raise ValueError("x must be a one-dimensional binary sequence (0/1)")
    return x


def _surprise(x, p1, eps=1e-12):
    p1 = np.clip(np.asarray(p1, dtype=float), eps, 1.0 - eps)
    if p1.shape != x.shape:
        raise ValueError("probability vector must match sequence shape")
    return -np.log(np.where(x == 1, p1, 1.0 - p1))


def fixed_base_rate(x, p1=0.2):
    """Outcome surprise under fixed Bernoulli event probability, in nats."""
    x = _binary(x)
    if not 0 < p1 < 1:
        raise ValueError("p1 must be strictly between 0 and 1")
    return _surprise(x, np.full(x.shape, p1))


def recent_window(x, window=10, alpha=1.0, beta=1.0):
    """Pre-outcome probability from a smoothed frequency in the prior window."""
    x = _binary(x)
    if window < 1 or alpha <= 0 or beta <= 0:
        raise ValueError("window, alpha, beta must be positive")
    p1 = np.empty(len(x))
    for t in range(len(x)):
        h = x[max(0, t-window):t]
        p1[t] = (h.sum() + alpha) / (len(h) + alpha + beta)
    return _surprise(x, p1)


def recursive_learning(x, p1_init=0.5, learning_rate=0.1):
    """Pre-outcome surprise under a delta-rule probability learner."""
    x = _binary(x)
    if not 0 < p1_init < 1 or not 0 < learning_rate <= 1:
        raise ValueError("p1_init must be in (0,1), learning_rate in (0,1]")
    p1 = np.empty(len(x))
    belief = float(p1_init)
    for t, outcome in enumerate(x):
        p1[t] = belief
        belief += learning_rate * (float(outcome) - belief)
    return _surprise(x, p1)


def leaky_beta_bernoulli(x, alpha_init=1.0, beta_init=4.0, leak=0.02):
    """Leaky Beta-Bernoulli predictive surprise.

    Excess evidence decays toward the prior before each prediction. This is
    one explicit operationalization, not a uniquely mandated Bayesian model.
    """
    x = _binary(x)
    if alpha_init <= 0 or beta_init <= 0 or not 0 <= leak <= 1:
        raise ValueError("prior parameters must be positive and leak in [0,1]")
    a, b = float(alpha_init), float(beta_init)
    p1 = np.empty(len(x))
    for t, outcome in enumerate(x):
        a = alpha_init + (1-leak) * (a-alpha_init)
        b = beta_init + (1-leak) * (b-beta_init)
        p1[t] = a / (a+b)
        if outcome == 1:
            a += 1
        else:
            b += 1
    return _surprise(x, p1)


def inter_event_interval_surprise(x):
    """Descriptive log-interval heuristic; not probability-derived surprise."""
    x = _binary(x)
    elapsed = 0
    out = np.empty(len(x))
    for t, outcome in enumerate(x):
        out[t] = np.log1p(elapsed)
        elapsed = 0 if outcome == 1 else elapsed + 1
    return out


def leaky_beta_kl_surprise(x, alpha_init=1.0, beta_init=4.0, leak=0.02):
    """Bayesian information gain KL(Beta posterior || Beta prior) per outcome.

    This is distinct from predictive outcome surprisal. Evidence decays toward
    the initial Beta prior before each new prediction.
    """
    from scipy.special import betaln, digamma

    x = _binary(x)
    if alpha_init <= 0 or beta_init <= 0 or not 0 <= leak <= 1:
        raise ValueError("prior parameters must be positive and leak in [0,1]")
    a, b = float(alpha_init), float(beta_init)
    out = np.empty(len(x))
    for t, outcome in enumerate(x):
        a = alpha_init + (1 - leak) * (a - alpha_init)
        b = beta_init + (1 - leak) * (b - beta_init)
        ap, bp = (a + 1, b) if outcome == 1 else (a, b + 1)
        out[t] = (
            betaln(a, b) - betaln(ap, bp)
            + (ap - a) * digamma(ap)
            + (bp - b) * digamma(bp)
            + (a + b - ap - bp) * digamma(ap + bp)
        )
        a, b = ap, bp
    return out


def adaptive_shannon_surprise(x, window=20, alpha=1.0, beta=1.0, log_base=2.0):
    """Causal sliding-window Shannon surprisal (published benchmark comparator).

    Only outcomes strictly before t estimate P(x_t). The first trial uses
    the Beta(alpha, beta) prior. Output is in the requested logarithm base.
    """
    x = _binary(x)
    if window < 1 or alpha <= 0 or beta <= 0 or log_base <= 0 or log_base == 1:
        raise ValueError("window/prior/log base must be valid and positive")
    p1 = np.empty(len(x), dtype=float)
    for t in range(len(x)):
        history = x[max(0, t - window):t]
        p1[t] = (history.sum() + alpha) / (len(history) + alpha + beta)
    surprise_nats = _surprise(x, p1)
    return surprise_nats / np.log(log_base)


def beta_posterior_kl_surprise(x, alpha_init=1.0, beta_init=1.0):
    """Exact non-leaky Beta(1,1) posterior information gain comparator.

    Returns KL[Beta posterior after x_t || Beta posterior before x_t].
    This is Bayesian information gain, not predictive outcome surprisal.
    """
    return leaky_beta_kl_surprise(
        x, alpha_init=alpha_init, beta_init=beta_init, leak=0.0
    )


def changepoint_predictive_surprise(
    x, hazard_rate=1 / 200, alpha_prior=1.0, beta_prior=1.0,
    max_run_length=500,
):
    """Correct Adams–MacKay BOCPD predictive surprisal and change probability.

    The changepoint branch uses the observation likelihood under the reset
    Beta prior. This differs from the released preprint implementation, whose
    reset mass uses the current run-length predictive likelihood and therefore
    yields a constant posterior changepoint probability equal to the hazard.
    Returns (predictive_surprisal_bits, posterior_changepoint_probability).
    """
    x = _binary(x)
    if not 0 < hazard_rate < 1 or alpha_prior <= 0 or beta_prior <= 0:
        raise ValueError("hazard must be in (0,1); Beta prior parameters positive")
    if max_run_length < 2:
        raise ValueError("max_run_length must be at least 2")
    n = len(x)
    cap = min(n + 1, int(max_run_length))
    run_prob = np.zeros(cap, dtype=float)
    run_prob[0] = 1.0
    alpha = np.full(cap, float(alpha_prior))
    beta = np.full(cap, float(beta_prior))
    surprise = np.empty(n, dtype=float)
    cp_prob = np.empty(n, dtype=float)
    reset_p1 = alpha_prior / (alpha_prior + beta_prior)

    for t, outcome in enumerate(x):
        active = min(t + 1, cap)
        p1 = alpha[:active] / (alpha[:active] + beta[:active])
        p_obs = np.where(outcome == 1, p1, 1.0 - p1)
        weighted = run_prob[:active] * p_obs
        marginal = max(float(weighted.sum()), 1e-300)
        surprise[t] = -np.log2(marginal)

        reset_likelihood = reset_p1 if outcome == 1 else 1.0 - reset_p1
        cp_mass = hazard_rate * reset_likelihood * float(run_prob[:active].sum())
        growth = weighted * (1.0 - hazard_rate)
        shift_len = min(active, cap - 1)
        new_prob = np.zeros(cap, dtype=float)
        new_prob[0] = cp_mass
        new_prob[1:shift_len + 1] = growth[:shift_len]
        evidence = float(new_prob.sum())
        if evidence <= 0:
            raise FloatingPointError("BOCPD evidence underflowed")
        new_prob /= evidence
        cp_prob[t] = new_prob[0]

        new_alpha = np.full(cap, float(alpha_prior))
        new_beta = np.full(cap, float(beta_prior))
        if outcome == 1:
            new_alpha[1:shift_len + 1] = alpha[:shift_len] + 1.0
            new_beta[1:shift_len + 1] = beta[:shift_len]
        else:
            new_alpha[1:shift_len + 1] = alpha[:shift_len]
            new_beta[1:shift_len + 1] = beta[:shift_len] + 1.0
        run_prob, alpha, beta = new_prob, new_alpha, new_beta

    return surprise, cp_prob


def released_changepoint_predictive_surprise(
    x, hazard_rate=1 / 200, alpha_prior=1.0, beta_prior=1.0,
    max_run_length=500,
):
    """Reproduce the public preprint code's change-point update for auditing.

    Its reset mass reuses each run-length hypothesis's current predictive
    likelihood. Consequently, posterior P(change point) is exactly hazard_rate
    after normalization. This function is retained only for reproducibility;
    use changepoint_predictive_surprise for the corrected BOCPD comparator.
    """
    x = _binary(x)
    if not 0 < hazard_rate < 1 or alpha_prior <= 0 or beta_prior <= 0:
        raise ValueError("hazard must be in (0,1); Beta prior parameters positive")
    if max_run_length < 2:
        raise ValueError("max_run_length must be at least 2")
    n = len(x)
    cap = min(n + 1, int(max_run_length))
    run_prob = np.zeros(cap, dtype=float)
    run_prob[0] = 1.0
    alpha = np.full(cap, float(alpha_prior))
    beta = np.full(cap, float(beta_prior))
    surprise = np.empty(n, dtype=float)
    cp_prob = np.empty(n, dtype=float)

    for t, outcome in enumerate(x):
        active = min(t + 1, cap)
        p1 = alpha[:active] / (alpha[:active] + beta[:active])
        p_obs = np.where(outcome == 1, p1, 1.0 - p1)
        weighted = run_prob[:active] * p_obs
        marginal = max(float(weighted.sum()), 1e-300)
        surprise[t] = -np.log2(marginal)
        growth = weighted * (1.0 - hazard_rate)
        cp_mass = float(np.sum(weighted * hazard_rate))
        shift_len = min(active, cap - 1)
        new_prob = np.zeros(cap, dtype=float)
        new_prob[0] = cp_mass
        new_prob[1:shift_len + 1] = growth[:shift_len]
        evidence = float(new_prob.sum())
        new_prob /= max(evidence, 1e-300)
        cp_prob[t] = new_prob[0]

        new_alpha = np.full(cap, float(alpha_prior))
        new_beta = np.full(cap, float(beta_prior))
        if outcome == 1:
            new_alpha[1:shift_len + 1] = alpha[:shift_len] + 1.0
        else:
            new_beta[1:shift_len + 1] = beta[:shift_len] + 1.0
        run_prob, alpha, beta = new_prob, new_alpha, new_beta

    return surprise, cp_prob


def retrospective_global_shannon_surprise(x, log_base=2.0):
    """Retrospective full-sequence Shannon estimate used by the prior preprint.

    This uses the empirical frequency across the entire sequence, including
    future outcomes. It is included only for reproduction/diagnostics and
    must never be treated as a causal pre-outcome predictor.
    """
    x = _binary(x)
    if log_base <= 0 or log_base == 1:
        raise ValueError("log_base must be positive and different from 1")
    if len(x) == 0:
        return np.empty(0, dtype=float)
    p1 = float(x.mean())
    p1 = np.clip(p1, 1e-12, 1 - 1e-12)
    return _surprise(x, np.full(len(x), p1)) / np.log(log_base)
