from cogsci_network_stability.behavior import read_behavior_tsv, reconcile_behavior


def test_behavior_reader_preserves_leading_zero_trigger_masks(tmp_path):
    path = tmp_path / "behavior.tsv"
    path.write_text(
        "trial\tcondition\tsequence\tresponse\tpartialScore\ttriggerCorrect\n"
        "1\t5\t12345\t02345\t4\t01111\n",
        encoding="utf-8",
    )
    behavior = read_behavior_tsv(path)
    assert behavior.loc[0, "triggerCorrect"] == "01111"
    assert isinstance(behavior.loc[0, "triggerCorrect"], str)

    import pandas as pd
    items = pd.DataFrame(
        [{
            "participant_id": "sub-test",
            "trial_number": 1,
            "block": 1,
            "condition": "memory",
            "sequence_length": 5,
            "correctness_mask": "01111",
        }]
    )
    _, qc = reconcile_behavior(items, behavior)
    assert qc["event_trigger_mask_mismatches"] == 0
    assert qc["sequence_or_mask_length_mismatches"] == 0
