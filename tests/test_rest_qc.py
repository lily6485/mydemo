import numpy as np
import mne

from cogsci_network_stability.rest_qc import compute_resting_qc


def test_resting_qc_returns_pyprep_bad_count_and_continuous_snr_proxy():
    sfreq = 250.0
    montage = mne.channels.make_standard_montage("colin27_1020")
    channels = montage.ch_names[:32]
    info = mne.create_info(channels, sfreq, ch_types="eeg")
    rng = np.random.default_rng(42)
    times = np.arange(int(60 * sfreq)) / sfreq
    common = 8e-6 * np.sin(2 * np.pi * 10 * times)
    data = common[None, :] + 1e-6 * rng.standard_normal((len(channels), len(times)))
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_montage(montage)

    result = compute_resting_qc(raw, random_state=7, run_ransac=False)
    assert result["bad_channel_count"] >= 0
    assert len(result["bad_channels"]) == result["bad_channel_count"]
    assert np.isfinite(result["resting_signal_quality"])
    assert result["resting_n_eeg_channels"] == len(channels)
    assert "P1-45Hz_over_P50-100Hz" in result["resting_signal_quality_definition"]
    raw.close()
