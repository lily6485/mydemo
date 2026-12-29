import numpy as np
import pytest
from cogsci_surprise.models import leaky_beta_kl_surprise
from cogsci_surprise.categorical_models import (
    fixed_uniform_surprise, same_category_interval, immediate_repetition,
    recent_window_categorical, recursive_categorical,
    leaky_dirichlet_predictive, leaky_dirichlet_kl,
)


def test_beta_kl_is_finite_positive_and_trial_aligned():
    x = np.array([0, 0, 1, 0, 1, 0])
    y = leaky_beta_kl_surprise(x)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert (y > 0).all()


def test_categorical_models_are_finite_and_trial_aligned():
    x = np.array([0, 1, 2, 0, 1, 4, 3, 0])
    models = [
        fixed_uniform_surprise(x), same_category_interval(x),
        immediate_repetition(x), recent_window_categorical(x),
        recursive_categorical(x), leaky_dirichlet_predictive(x),
        leaky_dirichlet_kl(x),
    ]
    assert all(y.shape == x.shape for y in models)
    assert all(np.isfinite(y).all() for y in models)
    assert np.allclose(fixed_uniform_surprise(x), np.log(5))


def test_categorical_predictors_are_causal():
    x1 = np.array([0, 1, 2, 0, 1])
    x2 = np.array([0, 1, 2, 0, 4])
    for model in (same_category_interval, recent_window_categorical,
                  recursive_categorical, leaky_dirichlet_predictive,
                  leaky_dirichlet_kl):
        np.testing.assert_allclose(model(x1)[:-1], model(x2)[:-1])


def test_categorical_invalid_inputs_raise():
    with pytest.raises(ValueError):
        recent_window_categorical(np.array([0, 5, 1]))
    with pytest.raises(ValueError):
        recursive_categorical(np.array([0, 1]), learning_rate=0)
