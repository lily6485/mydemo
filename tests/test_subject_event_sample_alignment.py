import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import mne

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_subject_event_sample_alignment.py"
_SPEC = importlib.util.spec_from_file_location("verify_subject_event_sample_alignment", _SCRIPT)
_AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AUDIT)


def _events():
    labels = [
        "control 01/05: listen to digit 1 (first) in 5 digit sequence",
        "control 02/05: listen to digit 2 (second) in 5 digit sequence",
        "control 03/05: listen to digit 3 (third) in 5 digit sequence",
        "control 04/05: listen to digit 4 (fourth) in 5 digit sequence",
        "control 05/05: listen to digit 5 (fifth) in 5 digit sequence",
    ]
    rows = []
    for i, label in enumerate(labels, start=1):
        rows.append({
            "onset": float(i),
            "sample": float(i * 100),
            "trial_type": label,
            "value": f"5{i:03d}05",
        })
    rows.append({
        "onset": 4.505,
        "sample": 450.5,
        "trial_type": "STATUS",
        "value": "boundary",
    })
    return pd.DataFrame(rows)


def test_event_audit_preserves_fractional_status_and_selects_three_task_anchors():
    result = _AUDIT.audit_event_sample_coordinates(
        _events(),
        participant_id="sub-test",
        sfreq=100.0,
        first_samp=0,
        n_times=1000,
    )
    assert result["n_task_item_events"] == 5
    assert result["n_status_rows"] == 1
    assert result["n_fractional_status_rows"] == 1
    assert result["maximum_sample_onset_discrepancy_samples"] == 0.0
    assert {x["segment"] for x in result["anchors"]} == {"start", "middle", "end"}
    assert result["fractional_status_rows"][0]["source_sample_float"] == 450.5


def test_waveform_anchor_check_reads_real_start_middle_end_samples():
    info = mne.create_info(["Fz"], 100.0, ch_types=["eeg"])
    times = np.arange(1000) / 100.0
    data = np.sin(2 * np.pi * 10 * times)[None, :]
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    result = _AUDIT.verify_waveform_anchors(
        raw,
        [
            {"segment": "start", "raw_relative_index": 100},
            {"segment": "middle", "raw_relative_index": 500},
            {"segment": "end", "raw_relative_index": 900},
        ],
    )
    assert [x["segment"] for x in result] == ["start", "middle", "end"]
    assert all(x["all_finite"] and x["n_samples_read"] == 40 for x in result)
    raw.close()
