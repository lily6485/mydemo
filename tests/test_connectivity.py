import numpy as np
import pytest

from cogsci_network_stability.connectivity import block_stability


def test_block_stability_reports_edge_diagnostics_when_networks_are_constant():
    matrices = [np.eye(4) for _ in range(4)]
    with pytest.raises(ValueError, match="upper-triangle diagnostics"):
        block_stability(matrices)


def test_debiased_wpli2_recovers_nonzero_lagged_connectivity_from_synthetic_epochs():
    from scipy.signal import butter, sosfiltfilt

    from cogsci_network_stability.connectivity import debiased_wpli2

    rng = np.random.default_rng(7)
    sfreq = 250.0
    sos = butter(4, [4.0, 7.0], btype="bandpass", fs=sfreq, output="sos")
    epochs = []
    delays = (0, 8, 16, 24)
    for _ in range(40):
        source = sosfiltfilt(sos, rng.standard_normal(1250))
        channels = np.stack([
            np.roll(source, delay) + 0.1 * rng.standard_normal(source.size)
            for delay in delays
        ])
        epochs.append(channels)
    matrix = debiased_wpli2(np.asarray(epochs), sfreq, fmin=4.0, fmax=7.0)
    edges = matrix[np.triu_indices(4, k=1)]
    assert np.isfinite(edges).all()
    assert np.max(np.abs(edges)) > 0
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 0.0)
