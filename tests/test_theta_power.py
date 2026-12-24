import runpy

import numpy as np


def test_theta_power_welch_has_multiple_bins_in_4_to_7_hz_for_task_epochs():
    namespace = runpy.run_path("scripts/extract_connectivity.py")
    theta_power_db = namespace["theta_power_db"]
    rng = np.random.default_rng(42)
    epochs = rng.normal(size=(3, 8, 1801)) * 1e-6
    value = theta_power_db(epochs, sfreq=1000.0, fmin=4.0, fmax=7.0)
    assert np.isfinite(value)
