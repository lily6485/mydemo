import numpy as np
import pytest
from cogsci_surprise.models import (
    fixed_base_rate, inter_event_interval_surprise, leaky_beta_bernoulli,
    recent_window, recursive_learning,
)


def test_fixed_base_rate_is_negative_log_probability():
    x = np.array([1, 0, 1])
    np.testing.assert_allclose(
        fixed_base_rate(x, p1=0.2),
        [-np.log(0.2), -np.log(0.8), -np.log(0.2)],
    )


@pytest.mark.parametrize("model", [
    fixed_base_rate, recent_window, recursive_learning,
    leaky_beta_bernoulli, inter_event_interval_surprise,
])
def test_models_return_finite_trial_aligned_values(model):
    result = model(np.array([0, 0, 1, 0, 1, 0]))
    assert result.shape == (6,)
    assert np.isfinite(result).all()


def test_predictors_are_causal():
    x1 = np.array([0, 1, 0, 1, 0])
    x2 = np.array([0, 1, 0, 1, 1])
    for model in (recent_window, recursive_learning, leaky_beta_bernoulli):
        np.testing.assert_allclose(model(x1)[:-1], model(x2)[:-1])


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        fixed_base_rate(np.array([0, 2, 1]))
    with pytest.raises(ValueError):
        recent_window(np.array([0, 1]), window=0)


def test_adaptive_shannon_uses_only_pre_outcome_history():
    from cogsci_surprise.models import adaptive_shannon_surprise
    x1 = np.array([0, 0, 1, 0, 1])
    x2 = np.array([0, 0, 1, 0, 0])
    np.testing.assert_allclose(
        adaptive_shannon_surprise(x1, window=20)[:-1],
        adaptive_shannon_surprise(x2, window=20)[:-1],
    )


def test_flat_prior_beta_kl_matches_nonleaky_beta_kl():
    from cogsci_surprise.models import beta_posterior_kl_surprise, leaky_beta_kl_surprise
    x = np.array([0, 1, 0, 0, 1, 0])
    np.testing.assert_allclose(
        beta_posterior_kl_surprise(x),
        leaky_beta_kl_surprise(x, alpha_init=1.0, beta_init=1.0, leak=0.0),
    )


def test_corrected_bocpd_differs_from_released_constant_hazard_update():
    from cogsci_surprise.models import (
        changepoint_predictive_surprise,
        released_changepoint_predictive_surprise,
    )
    x = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1])
    _, corrected_cp = changepoint_predictive_surprise(x, hazard_rate=1/10)
    _, released_cp = released_changepoint_predictive_surprise(x, hazard_rate=1/10)
    assert np.isfinite(corrected_cp).all()
    assert np.isfinite(released_cp).all()
    assert np.allclose(released_cp, 1/10)
    assert not np.allclose(corrected_cp, 1/10)


def test_retrospective_global_shannon_is_explicitly_future_dependent():
    from cogsci_surprise.models import retrospective_global_shannon_surprise
    x1 = np.array([0, 0, 1, 0, 1, 0])
    x2 = np.array([0, 0, 1, 0, 0, 0])
    # The first four observations are identical, but the full-sequence
    # empirical base rate differs, so the retrospective predictor changes.
    assert not np.allclose(
        retrospective_global_shannon_surprise(x1)[:4],
        retrospective_global_shannon_surprise(x2)[:4],
    )
