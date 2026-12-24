import numpy as np
import pandas as pd
import mne

from cogsci_network_stability.eeg import make_epochs


def test_make_epochs_rounds_half_sample_event_to_nearest_even_index():
    sfreq = 100.0
    info = mne.create_info(["Fz"], sfreq, ch_types=["eeg"])
    raw = mne.io.RawArray(
        np.zeros((1, 500), dtype=float),
        info,
        verbose="ERROR",
    )
    selected = pd.DataFrame([{
        "participant_id": "sub-test",
        "trial_number": 1,
        "block": 1,
        "condition": "memory",
        "sequence_length": 5,
        "position": 1,
        "onset": 1.015,
        "sample": 101.5,
    }])

    epochs = make_epochs(raw, selected, tmin=0.0, tmax=0.1)

    assert epochs.events[0, 0] == 102
    metadata = epochs.metadata.iloc[0]
    assert metadata.source_sample_float == 101.5
    assert metadata.sample_index_used == 102
    assert metadata.sample_rounding_offset_samples == 0.5
    raw.close()
