import pandas as pd
import pytest

from cogsci_network_stability.events import (
    complete_block_summary, encode_event_value, item_metadata, parse_event_value,
    parse_item_label, trial_table, validate_event_codebook,
)
from cogsci_network_stability.behavior import score_from_transcription
from cogsci_network_stability.eeg import make_epochs
from cogsci_network_stability.splits import block_splits, validate_block_design


def test_parse_memory_and_control_labels():
    assert parse_item_label("memory 04/09 error: memorize digit 4; forgotten") == {
        "condition": "memory", "position": 4, "sequence_length": 9, "correct": 0
    }
    assert parse_item_label("control 02/13: listen to digit 2") == {
        "condition": "control", "position": 2, "sequence_length": 13, "correct": None
    }
    assert parse_item_label("STATUS") is None


def make_complete_events(n_blocks=8):
    rows = []
    onset = 0.0
    # 3 control sequences, 12 memory sequences, 3 control sequences.
    for _block in range(n_blocks):
        for phase in ("control", "memory", "control"):
            lengths = [5, 9, 13] if phase == "control" else [5, 9, 13] * 4
            for length in lengths:
                for position in range(1, length + 1):
                    if phase == "control":
                        label = f"control {position:02d}/{length:02d}: listen"
                    else:
                        label = f"memory {position:02d}/{length:02d} correct: recalled"
                    parsed = parse_item_label(label)
                    rows.append({
                        "onset": onset,
                        "sample": int(onset * 1000),
                        "trial_type": label,
                        "value": encode_event_value(parsed),
                    })
                    onset += 2.0
    return pd.DataFrame(rows)


def test_trigger_codes_decode_and_round_trip_ds003838_examples():
    examples = [
        ("control 09/13: listen to digit 9 in 13 digit sequence", "500913",
         {"condition": "control", "position": 9, "sequence_length": 13, "correct": None}),
        ("memory 04/09 error: memorize digit 4; forgotten", "6004090",
         {"condition": "memory", "position": 4, "sequence_length": 9, "correct": 0}),
        ("memory 10/13 correct: memorize digit 10; correctly recalled", "6010131",
         {"condition": "memory", "position": 10, "sequence_length": 13, "correct": 1}),
    ]
    for label, code, expected in examples:
        parsed_label = parse_item_label(label)
        decoded = parse_event_value(code)
        assert encode_event_value(parsed_label) == code
        assert {k: decoded[k] for k in expected} == expected


def test_event_codebook_checks_events_tsv_values_against_sidecar():
    events = pd.DataFrame({
        "trial_type": [
            "control 01/05: listen to digit 1 (first) in 5 digit sequence",
            "memory 01/05 correct: memorize digit 1 (first) in 5 digit sequence; correctly recalled",
            "STATUS",
        ],
        "value": ["500105", "6001051", "boundary"],
    })
    sidecar = {"value": {"Levels": {
        "x500105": events.iloc[0].trial_type,
        "x6001051": events.iloc[1].trial_type,
    }}}
    mapping = validate_event_codebook(events, sidecar)
    assert len(mapping) == 3
    assert sum(row["n_observed"] for row in mapping) == 3
    assert all(row["consistent"] for row in mapping)


def test_item_metadata_rejects_trigger_code_mismatch():
    events = pd.DataFrame({
        "onset": [1.0], "sample": [1000],
        "trial_type": ["memory 01/05 correct: memorize digit 1 in 5 digit sequence"],
        "value": ["6001050"],
    })
    with pytest.raises(ValueError, match="event value/label mismatch"):
        item_metadata(events, "sub-test")


def test_event_codebook_rejects_sidecar_label_mismatch():
    events = pd.DataFrame({
        "trial_type": ["control 01/05: listen to digit 1 in 5 digit sequence"],
        "value": ["500105"],
    })
    sidecar = {"value": {"Levels": {"x500105": "wrong event label"}}}
    with pytest.raises(ValueError, match="sidecar mismatch"):
        validate_event_codebook(events, sidecar)


def test_reconstruct_one_complete_block():
    items = item_metadata(make_complete_events(), "sub-test")
    trials = trial_table(items)
    qc = validate_block_design(trials)
    assert len(trials) == 8 * 18
    assert qc["valid"] is True
    assert qc["n_blocks"] == 8
    assert (trials.condition == "memory").sum() == 8 * 12
    assert (trials.condition == "control").sum() == 8 * 6


def test_split_definitions_are_non_overlapping_and_follow_blueprint():
    primary = block_splits(9)
    odd, even = primary["odd_even"]
    assert odd == [1, 3, 5, 7, 9]
    assert even == [2, 4, 6, 8]
    assert not set(odd).intersection(even)
    assert set(odd).union(even) == set(range(1, 10))

    front, back = primary["front_back"]
    assert front == [1, 2, 3, 4]
    assert back == [6, 7, 8, 9]
    assert not set(front).intersection(back)
    assert set(range(1, 10)) - set(front) - set(back) == {5}

    sensitivity = block_splits(8)
    for a, b in sensitivity.values():
        assert len(a) == len(b) == 4
        assert not set(a).intersection(b)
        assert set(a).union(b) == set(range(1, 9))


def test_partial_score_uses_same_serial_position():
    assert score_from_transcription("416058972", "40615897") == 6


def test_make_epochs_sorts_events_and_metadata_together():
    import mne
    import numpy as np

    info = mne.create_info(["Fz", "Pz"], sfreq=1000.0, ch_types=["eeg", "eeg"])
    raw = mne.io.RawArray(np.zeros((2, 10000)), info, verbose="ERROR")
    selected = pd.DataFrame(
        {
            "sample": [6000, 2000, 4000],
            "participant_id": ["sub-test"] * 3,
            "trial_number": [3, 1, 2],
            "block": [1, 1, 1],
            "condition": ["memory"] * 3,
            "sequence_length": [5] * 3,
            "position": [1] * 3,
        }
    )
    epochs = make_epochs(raw, selected)
    assert epochs.metadata["trial_number"].tolist() == [1, 2, 3]
    assert epochs.events[:, 0].tolist() == [2000, 4000, 6000]



def test_partial_trailing_control_sequences_do_not_create_a_tenth_complete_block():
    events = make_complete_events(n_blocks=9)
    onset = float(events.onset.max()) + 2.0
    for length in (5, 9, 13):
        for position in range(1, length + 1):
            label = f"control {position:02d}/{length:02d}: extra trailing passive trial"
            events.loc[len(events)] = {
                "onset": onset,
                "sample": int(onset * 1000),
                "trial_type": label,
                "value": "5" + f"{position:03d}{length:02d}",
            }
            onset += 2.0
    items = item_metadata(events, "sub-042")
    trials = trial_table(items)
    summary = complete_block_summary(trials)
    assert summary == {
        "n_complete_blocks": 9,
        "partial_tail_trial_count": 3,
        "partial_tail_memory_trials": 0,
        "partial_tail_control_trials": 3,
    }
    complete = trials.loc[trials.block <= summary["n_complete_blocks"]]
    assert validate_block_design(complete)["valid"] is True


def test_incomplete_interior_block_is_rejected():
    events = make_complete_events(n_blocks=2)
    items = item_metadata(events, "sub-test")
    trials = trial_table(items)
    # Remove one complete trial from block 1; the later complete block must not
    # be silently renumbered or accepted as a partial trailing block.
    trials = trials.loc[~((trials.block == 1) & (trials.block_trial == 18))]
    with pytest.raises(ValueError, match="incomplete trailing block"):
        complete_block_summary(trials)
