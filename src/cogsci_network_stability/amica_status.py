"""Interpret pAMICA stop reasons without conflating usability and convergence."""

from __future__ import annotations

_CONVERGENCE_STOPS = {
    "lrate_floor",
    "grad_norm_floor",
    "min_dll",
    "grad_norm",
}


def classify_amica_fit_status(
    fit_usable: bool, stop_reason: str | None
) -> dict[str, bool]:
    """Return separate flags for usable output and convergence-criterion stop.

    The pAMICA MNE converged_ flag means the fit ended in a usable,
    non-degenerate state. A max_iter stop can be usable without meeting a
    convergence criterion. See the pAMICA MNE-compatibility and AMICA API docs.
    """
    reason = None if stop_reason is None else str(stop_reason)
    return {
        "fit_usable": bool(fit_usable),
        "convergence_criteria_met": reason in _CONVERGENCE_STOPS,
        "stopped_by_max_iter": reason == "max_iter",
    }
