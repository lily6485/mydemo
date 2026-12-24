import numpy as np
import mne
import pytest

from cogsci_network_stability.preprocessing import (
    apply_average_reference,
    apply_source_paper_csd,
    assert_complete_eeg_montage,
)


def _epochs_with_standard_montage(n_channels=32):
    montage = mne.channels.make_standard_montage("colin27_1020")
    names = montage.ch_names[:n_channels]
    info = mne.create_info(names, sfreq=1000.0, ch_types="eeg")
    info.set_montage(montage)
    rng = np.random.default_rng(42)
    data = rng.normal(scale=1e-6, size=(5, n_channels, 500))
    return mne.EpochsArray(data, info, verbose="ERROR")


def test_average_reference_and_source_csd_are_finite():
    epochs = _epochs_with_standard_montage()
    raw = mne.io.RawArray(
        epochs.get_data()[0],
        epochs.info.copy(),
        verbose="ERROR",
    )
    apply_average_reference(raw)
    assert raw.info["custom_ref_applied"] is not None
    result = apply_source_paper_csd(epochs)
    assert result.get_data().shape == epochs.get_data().shape
    assert np.isfinite(result.get_data()).all()


def test_csd_fails_closed_without_montage():
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=1000.0, ch_types="eeg")
    epochs = mne.EpochsArray(np.zeros((3, 3, 100)), info, verbose="ERROR")
    with pytest.raises(ValueError, match="montage is missing"):
        apply_source_paper_csd(epochs)
