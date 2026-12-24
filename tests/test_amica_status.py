from cogsci_network_stability.amica_status import classify_amica_fit_status


def test_max_iter_is_usable_but_not_a_convergence_criterion():
    result = classify_amica_fit_status(True, "max_iter")
    assert result == {
        "fit_usable": True,
        "convergence_criteria_met": False,
        "stopped_by_max_iter": True,
    }


def test_non_degenerate_convergence_stops_are_distinguished():
    for reason in ("lrate_floor", "grad_norm_floor", "min_dll", "grad_norm"):
        result = classify_amica_fit_status(True, reason)
        assert result["fit_usable"] is True
        assert result["convergence_criteria_met"] is True
        assert result["stopped_by_max_iter"] is False


def test_degenerate_or_missing_fit_status_is_not_reported_as_converged():
    for reason in ("nan_ll", "singular_ll", "nan_direction", "nan_params", None):
        result = classify_amica_fit_status(False, reason)
        assert result["fit_usable"] is False
        assert result["convergence_criteria_met"] is False
        assert result["stopped_by_max_iter"] is False
