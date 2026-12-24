"""Source-paper EEG preprocessing steps that can be reproduced in MNE.

AMICA decomposition and manual component/epoch decisions are intentionally
not approximated here. These helpers implement average reference and the
published spherical-spline CSD parameters only.
"""
from __future__ import annotations

import numpy as np


def assert_complete_eeg_montage(inst) -> dict[str, object]:
    """Require finite 3-D sensor positions for every EEG channel."""
    eeg = inst.copy().pick("eeg")
    montage = eeg.get_montage()
    if montage is None:
        raise ValueError("EEG montage is missing; CSD requires electrode positions")
    positions = montage.get_positions()["ch_pos"]
    missing = [
        name for name in eeg.ch_names
        if name not in positions
        or np.asarray(positions[name]).shape != (3,)
        or not np.isfinite(positions[name]).all()
        or np.linalg.norm(positions[name]) == 0
    ]
    if missing:
        raise ValueError(f"EEG channels lack valid 3-D positions: {missing}")
    return {
        "n_eeg_channels": len(eeg.ch_names),
        "located_eeg_channels": len(eeg.ch_names) - len(missing),
        "channel_names": list(eeg.ch_names),
    }


def apply_average_reference(raw):
    """Apply the source paper's average EEG reference in-place."""
    if not raw.copy().pick("eeg").ch_names:
        raise ValueError("No EEG channels available for average reference")
    raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
    return raw


def apply_source_paper_csd(epochs):
    """Apply spherical-spline surface Laplacian using source-paper parameters.

    Parameters match the 2023 paper's CSD toolbox settings:
    50 Legendre terms/iterations, stiffness m=4, lambda=1e-5.
    """
    assert_complete_eeg_montage(epochs)
    from mne.preprocessing import compute_current_source_density

    result = compute_current_source_density(
        epochs,
        sphere="auto",
        lambda2=1e-5,
        stiffness=4,
        n_legendre_terms=50,
        copy=True,
        verbose="ERROR",
    )
    data = result.get_data()
    if not np.isfinite(data).all():
        raise ValueError("CSD output contains non-finite values")
    return result


def source_preprocessing_parameters() -> dict[str, object]:
    return {
        "filter_hz": [1.0, 45.0],
        "reference": "average",
        "csd": {
            "method": "MNE spherical-spline surface Laplacian",
            "n_legendre_terms": 50,
            "stiffness": 4,
            "lambda2": 1e-5,
            "sphere": "auto",
        },
        "not_reproduced": [
            "AMICA ICA decomposition",
            "manual eye-movement/single-electrode component removal",
            "visual residual-artifact epoch rejection",
        ],
    }
