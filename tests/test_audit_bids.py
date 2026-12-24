import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_bids.py"
_SPEC = importlib.util.spec_from_file_location("audit_bids", _SCRIPT)
_AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AUDIT)


def _make_subject(
    root: Path, *, partial_tail=False, missing_verbatim=False,
    mismatch_verbatim=False, half_sample_event=False
):
    participant = "sub-001"
    eeg = root / participant / "eeg"
    beh = root / participant / "beh"
    eeg.mkdir(parents=True)
    beh.mkdir(parents=True)

    events = []
    behavior = []
    levels = {}
    onset = 1.0
    global_trial = 0
    for block in range(1, 9):
        schedule = (
            [("control", n) for n in (5, 9, 13)]
            + [("memory", n) for _ in range(4) for n in (5, 9, 13)]
            + [("control", n) for n in (5, 9, 13)]
        )
        for condition, length in schedule:
            global_trial += 1
            response = "".join(str((i % 9) + 1) for i in range(length))
            trigger = "1" * length
            for position in range(1, length + 1):
                prefix = "control" if condition == "control" else "memory"
                correctness = "" if condition == "control" else " correct"
                label = (
                    f"{prefix} {position:02d}/{length:02d}{correctness}: "
                    f"digit {position} in {length} digit sequence"
                )
                value = (
                    f"5{position:03d}{length:02d}"
                    if condition == "control"
                    else f"6{position:03d}{length:02d}1"
                )
                levels[f"x{value}"] = label
                event_onset = onset
                events.append({
                    "onset": event_onset,
                    "duration": 1.0,
                    "sample": event_onset * 1000,
                    "trial_type": label,
                    "response_time": "n/a",
                    "stim_file": "n/a",
                    "value": value,
                })
                onset += 2.0
            if condition == "memory":
                response_value = (
                    "" if (missing_verbatim and global_trial == 4)
                    else "99999" if (mismatch_verbatim and global_trial == 4)
                    else response
                )
                behavior.append({
                    "participant_id": participant,
                    "task": "memory",
                    "condition": length,
                    "trial": global_trial,
                    "sequence": response,
                    "response": response_value,
                    "NCorrect": length,
                    "partialScore": length,
                    "triggerCorrect": trigger,
                })

    if partial_tail:
        for length in (5, 9, 13):
            global_trial += 1
            for position in range(1, length + 1):
                label = (
                    f"control {position:02d}/{length:02d}: "
                    f"digit {position} in {length} digit sequence"
                )
                value = f"5{position:03d}{length:02d}"
                levels[f"x{value}"] = label
                events.append({
                    "onset": onset,
                    "duration": 1.0,
                    "sample": int(onset * 1000),
                    "trial_type": label,
                    "response_time": "n/a",
                    "stim_file": "n/a",
                    "value": value,
                })
                onset += 2.0

    if half_sample_event:
        boundary_onset = onset + 0.0005
        events.append({
            "onset": boundary_onset,
            "duration": "n/a",
            "sample": boundary_onset * 1000,
            "trial_type": "STATUS",
            "response_time": "n/a",
            "stim_file": "n/a",
            "value": "boundary",
        })

    events_path = eeg / f"{participant}_task-memory_events.tsv"
    sidecar_path = eeg / f"{participant}_task-memory_events.json"
    behavior_path = beh / f"{participant}_task-memory_beh.tsv"
    eeg_json_path = eeg / f"{participant}_task-memory_eeg.json"
    set_path = eeg / f"{participant}_task-memory_eeg.set"
    pd.DataFrame(events).to_csv(events_path, sep="\t", index=False)
    sidecar_path.write_text(json.dumps({
        "onset": {"Description": "Event onset", "Units": "seconds"},
        "value": {"Description": "Trigger Code", "Levels": levels},
    }))
    pd.DataFrame(behavior).to_csv(behavior_path, sep="\t", index=False)
    eeg_json_path.write_text(json.dumps({
        "SamplingFrequency": 1000,
        "EEGChannelCount": 63,
        "EEGReference": "FCz",
        "PowerLineFrequency": 50,
    }))
    set_path.write_bytes(b"annex pointer placeholder")
    return participant


def test_audit_subject_emits_event_dictionary_trial_and_item_manifests(tmp_path):
    participant = _make_subject(tmp_path)
    report, trials, items, raw_events, orphans, dictionary = _AUDIT.audit_subject(
        tmp_path, participant
    )
    trial_frame = pd.DataFrame(trials)
    item_frame = pd.DataFrame(items)
    raw_event_frame = pd.DataFrame(raw_events)

    assert report["status"] == "ok"
    assert report["n_complete_blocks"] == 8
    assert report["n_memory_trials_complete"] == 96
    assert report["n_control_trials_complete"] == 48
    assert report["max_sample_onset_error_samples"] == pytest.approx(0.0)
    assert report["onset_units_from_events_sidecar"] == "seconds"
    assert report["start_max_error_samples"] == pytest.approx(0.0)
    assert report["middle_max_error_samples"] == pytest.approx(0.0)
    assert report["end_max_error_samples"] == pytest.approx(0.0)
    assert len(trial_frame) == 144
    assert len(item_frame) == sum(
        5 * 6 + 9 * 6 + 13 * 6 for _ in range(8)
    )
    assert trial_frame["valid_for_primary_analysis"].all()
    assert item_frame["source_event_row_index"].min() == 0
    assert item_frame["source_event_row_index"].max() == len(item_frame) - 1
    assert all(row["consistent"] for row in dictionary["mapping"])
    assert len(raw_event_frame) == report["n_event_rows"]
    assert raw_event_frame.source_event_row_index.min() == 0
    assert raw_event_frame.source_event_row_index.max() == len(raw_event_frame) - 1
    assert raw_event_frame.is_boundary_marker.sum() == 0
    assert orphans == []


def test_missing_verbatim_response_does_not_invalidate_scored_trial(tmp_path):
    participant = _make_subject(tmp_path, missing_verbatim=True)
    _report, trials, _items, _raw_events, _orphans, _dictionary = _AUDIT.audit_subject(
        tmp_path, participant
    )
    memory_trial = next(row for row in trials if row["condition"] == "memory")
    assert memory_trial["verbatim_response_available"] is False
    assert memory_trial["partial_score_matches_trigger"] is True
    assert memory_trial["valid_for_primary_analysis"] is True
    assert memory_trial["exclusion_reason"] == ""
    retention = _AUDIT.retention_by_participant_condition(pd.DataFrame(trials))
    memory_cells = retention.loc[retention.condition == "memory"]
    control_cells = retention.loc[retention.condition == "control"]
    assert memory_cells.n_missing_verbatim_responses.sum() == 1
    assert control_cells.n_missing_verbatim_responses.sum() == 0


def test_partial_trailing_block_is_preserved_but_excluded_from_primary(tmp_path):
    participant = _make_subject(tmp_path, partial_tail=True)
    report, trials, items, raw_events, _orphans, _dictionary = _AUDIT.audit_subject(
        tmp_path, participant
    )
    trial_frame = pd.DataFrame(trials)
    item_frame = pd.DataFrame(items)
    raw_event_frame = pd.DataFrame(raw_events)

    assert report["status"] == "ok"
    assert report["n_complete_blocks"] == 8
    tail = trial_frame.loc[~trial_frame["complete_block"]]
    assert len(tail) == 3
    assert not tail["valid_for_primary_analysis"].any()
    assert set(tail["exclusion_reason"]) == {"partial_trailing_block"}
    assert (~item_frame["complete_block"]).sum() == 27
    assert len(raw_event_frame) == len(item_frame)
    assert raw_event_frame.is_boundary_marker.sum() == 0
    retention = _AUDIT.retention_by_participant_condition(trial_frame)
    assert (retention.n_partial_tail_trials.sum()) == 3
    assert (retention.loc[retention.condition == "control", "n_valid_trials"] == 16).all()



def test_audit_preserves_half_sample_boundary_timing_and_reports_rounding(tmp_path):
    participant = _make_subject(tmp_path, half_sample_event=True)
    report, _trials, _items, raw_events, _orphans, _dictionary = _AUDIT.audit_subject(
        tmp_path, participant
    )
    raw_frame = pd.DataFrame(raw_events)
    assert report["n_noninteger_event_sample_values"] == 1
    assert report["max_event_sample_rounding_offset_samples"] == pytest.approx(0.5)
    half_sample = raw_frame.loc[
        raw_frame.is_boundary_marker
        & np.isclose(raw_frame.source_sample_float.to_numpy(dtype=float) % 1.0, 0.5)
    ].iloc[0]
    assert half_sample.sample_index_used == int(round(half_sample.source_sample_float))
    assert abs(half_sample.sample_rounding_offset_samples) == pytest.approx(0.5)



def test_raw_event_manifest_preserves_fractional_status_boundary_row(tmp_path):
    participant = _make_subject(tmp_path, half_sample_event=True)
    _report, _trials, _items, raw_events, _orphans, _dictionary = _AUDIT.audit_subject(
        tmp_path, participant
    )
    raw_frame = pd.DataFrame(raw_events)
    boundary = raw_frame.loc[
        raw_frame.is_boundary_marker
        & np.isclose(raw_frame.source_sample_float.to_numpy(dtype=float) % 1.0, 0.5)
    ].iloc[0]
    assert boundary.sample_index_used == int(round(boundary.source_sample_float))
    assert abs(boundary.sample_rounding_offset_samples) == pytest.approx(0.5)
    assert boundary.valid_for_primary_analysis is pd.NA or pd.isna(
        boundary.valid_for_primary_analysis
    )
    assert boundary.exclusion_reason == "status_boundary_marker"



def test_verbatim_transcription_mismatch_is_audited_not_silently_substituted(tmp_path):
    participant = _make_subject(tmp_path, mismatch_verbatim=True)
    _report, trials, _items, _raw_events, _orphans, _dictionary = _AUDIT.audit_subject(
        tmp_path, participant
    )
    trial = next(row for row in trials if row["condition"] == "memory")
    assert trial["recomputed_transcription_score"] == 0
    assert trial["transcription_score_matches_partial"] is False
    # The outcome source remains the event-aligned partialScore; transcript
    # mismatch is recorded separately rather than silently replacing it.
    assert trial["valid_for_primary_analysis"] is True
    assert trial["partial_score_matches_trigger"] is True
