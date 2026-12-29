from scripts.audit_bids_events import summarize_events


def _write_sidecar(path, sfreq=500):
    (path.parent / path.name.replace("_events.tsv", "_eeg.json")).write_text(
        '{"SamplingFrequency":%d}' % sfreq, encoding="utf-8"
    )


def test_pursue_event_audit_counts_codes_and_checks_order(tmp_path):
    p = tmp_path / "sub-1001" / "eeg" / "sub-1001_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    p.write_text(
        "onset\tduration\tsample\tvalue\n"
        "0\t0\t0\tboundary\n"
        "1.0\t0.2\t500\t11\n"
        "2.0\t0\t1000\t201\n"
        "3.0\t0.2\t1500\t12\n"
        "4.0\t0\t2000\t202\n", encoding="utf-8"
    )
    _write_sidecar(p)
    row, counts, sidecar, _ = summarize_events(p, "pursue")
    assert row["stimulus_rows"] == 2
    assert row["correct_response_rows"] == 1
    assert row["incorrect_response_rows"] == 1
    assert row["onset_monotonic"] and row["sample_monotonic"]
    assert row["sampling_frequency_hz"] == 500
    assert row["onset_sample_residual_max_abs_samples_diagnostic"] == 0
    assert counts["11"] == 1 and counts["12"] == 1
    assert sidecar is not None


def test_event_audit_flags_unknown_code_and_nonmonotonic_sample(tmp_path):
    p = tmp_path / "sub-1002" / "eeg" / "sub-1002_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    p.write_text(
        "onset\tduration\tsample\tvalue\n"
        "1\t0\t100\t11\n"
        "2\t0\t90\t1\n", encoding="utf-8"
    )
    row, _, _, _ = summarize_events(p, "pursue")
    assert not row["sample_monotonic"]
    assert row["review_required"]
    assert "unknown_codes_during_task_review" in row["review_flags"]


def test_pursue_210_rows_detects_initial_segment_and_five_blocks(tmp_path):
    p = tmp_path / "sub-1003" / "eeg" / "sub-1003_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    rows = ["onset\tduration\tsample\tvalue", "0\t0\t0\tboundary"]
    for i in range(10):
        rows.append(f"{i + 1}\t0.002\t{(i + 1) * 500}\t4{(i % 5) + 1}")
    for i in range(200):
        rows.append(f"{i + 11}\t0.002\t{(i + 11) * 500}\t{((i // 40) % 5) + 1}{(i % 5) + 1}")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_sidecar(p)
    row, _, _, trials = summarize_events(p, "pursue")
    assert row["stimulus_rows"] == 210
    assert row["candidate_initial_segment_length"] == 10
    assert row["candidate_task_sequence_complete"]
    assert row["post_initial_segment_stimulus_rows_candidate"] == 200
    assert sum(t["candidate_initial_segment_event"] for t in trials) == 10
    assert sum(not t["candidate_initial_segment_event"] for t in trials) == 200


def test_pursue_partial_initial_segment_keeps_complete_five_by_forty_task(tmp_path):
    p = tmp_path / "sub-1056" / "eeg" / "sub-1056_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    rows = ["onset\tduration\tsample\tvalue", "0\t0\t0\tboundary"]
    for i in range(8):
        rows.append(f"{i + 1}\t0.002\t{(i + 1) * 500}\t2{(i % 5) + 1}")
    for block, digit in enumerate([3, 5, 4, 1, 2]):
        for i in range(40):
            t = i + 9 + block * 40
            rows.append(f"{t}\t0.002\t{t * 500}\t{digit}{(i % 5) + 1}")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_sidecar(p)
    row, _, _, trials = summarize_events(p, "pursue")
    assert row["candidate_initial_segment_length"] == 8
    assert row["post_initial_segment_stimulus_rows_candidate"] == 200
    assert row["candidate_task_sequence_complete"]
    assert sum(t["candidate_initial_segment_event"] for t in trials) == 8
    assert sum(not t["candidate_initial_segment_event"] for t in trials) == 200


def test_pursue_200_trials_without_initial_segment_is_complete(tmp_path):
    p = tmp_path / "sub-1036" / "eeg" / "sub-1036_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    rows = ["onset\tduration\tsample\tvalue", "0\t0\t0\tboundary"]
    for block, digit in enumerate([1, 2, 3, 5, 4]):
        for i in range(40):
            t = i + block * 40 + 1
            rows.append(f"{t}\t0.002\t{t * 500}\t{digit}{(i % 5) + 1}")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_sidecar(p)
    row, _, _, trials = summarize_events(p, "pursue")
    assert row["candidate_initial_segment_length"] == 0
    assert row["candidate_task_sequence_complete"]
    assert row["post_initial_segment_stimulus_rows_candidate"] == 200
    assert sum(not t["candidate_initial_segment_event"] for t in trials) == 200


def test_pursue_condition_specific_accuracy_and_preserves_multiple_responses(tmp_path):
    # The leading segment is not assumed to be practice; all events remain auditable.
    p = tmp_path / "sub-1007" / "eeg" / "sub-1007_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    p.write_text(
        "onset\tduration\tsample\tvalue\n"
        "1.0\t0.2\t500\t11\n"
        "1.3\t0\t650\t202\n"
        "1.5\t0\t750\t201\n"
        "3.0\t0.2\t1500\t12\n"
        "3.3\t0\t1650\t202\n",
        encoding="utf-8",
    )
    _write_sidecar(p)
    row, _, _, trials = summarize_events(p, "pursue")
    assert row["candidate_task_target_trials"] == 1
    assert row["candidate_task_nontarget_trials"] == 1
    assert row["candidate_task_target_accuracy"] == 0
    assert row["candidate_task_nontarget_accuracy"] == 0
    assert row["candidate_task_accuracy_below_78pct_both_conditions"]
    assert "candidate_task_accuracy_below_78pct_both_conditions_review" in row["review_flags"]
    assert trials[0]["matched_response_code_200_1000ms"] == "202"
    assert trials[0]["valid_response_count_200_1000ms"] == 2
    assert trials[0]["valid_response_codes_200_1000ms"] == "202;201"


def test_pursue_numeric_category_indices_do_not_claim_letter_identity(tmp_path):
    p = tmp_path / "sub-1008" / "eeg" / "sub-1008_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    p.write_text(
        "onset\tduration\tsample\tvalue\n"
        "1.0\t0.2\t500\t12\n"
        "2.0\t0.2\t1000\t21\n"
        "3.0\t0.2\t1500\t1\n"
        "4.0\t0.2\t2000\t221\n",
        encoding="utf-8",
    )
    row, counts, _, trials = summarize_events(p, "pursue")
    assert (trials[0]["designated_target_letter"], trials[0]["physical_stimulus_letter"]) == ("", "")
    assert trials[0]["letter_mapping_provenance"] == ""
    assert trials[0]["designated_target_category_index"] == "1"
    assert trials[0]["physical_stimulus_category_index"] == "2"
    assert trials[1]["designated_target_category_index"] == "2"
    assert trials[1]["physical_stimulus_category_index"] == "1"
    assert "literal_A_to_E_unverified" in trials[0]["category_mapping_provenance"]
    # Codes 1 and 221 are not two-digit stimulus events and stay outside the decoded trial table.
    assert len(trials) == 2
    assert counts["1"] == counts["221"] == 1
    assert row["unknown_1_rows"] == row["unknown_221_rows"] == 1


def test_pursue_incomplete_recording_still_detects_ten_event_leadin(tmp_path):
    p = tmp_path / "sub-1002" / "eeg" / "sub-1002_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    rows = ["onset\tduration\tsample\tvalue", "0\t0\t0\tboundary"]
    digits = [1] * 10 + [3] * 40 + [1] * 40 + [2] * 40 + [5] * 40 + [4] * 11
    for i, d in enumerate(digits, start=1):
        rows.append(f"{i}\t0.002\t{i * 500}\t{d}{(i % 5) + 1}")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_sidecar(p)
    row, _, _, trials = summarize_events(p, "pursue")
    assert row["stimulus_rows"] == 181
    assert row["candidate_initial_segment_length"] == 10
    assert row["candidate_initial_segment_pattern"] == "10_event_leadin_in_incomplete_recording"
    assert not row["candidate_task_sequence_complete"]
    assert sum(t["candidate_initial_segment_event"] for t in trials) == 10
    assert sum(not t["candidate_initial_segment_event"] for t in trials) == 171


def test_pursue_partial_leadin_is_detected_before_incomplete_blocks(tmp_path):
    p = tmp_path / "sub-1035" / "eeg" / "sub-1035_task-VisualOddball_events.tsv"
    p.parent.mkdir(parents=True)
    rows = ["onset\tduration\tsample\tvalue", "0\t0\t0\tboundary"]
    digits = [4] * 3 + [4] * 40 + [5] * 40 + [1] * 40 + [3] * 40 + [2] * 40
    for i, d in enumerate(digits, start=1):
        rows.append(f"{i}\t0.002\t{i * 500}\t{d}{(i % 5) + 1}")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_sidecar(p)
    row, _, _, trials = summarize_events(p, "pursue")
    assert row["candidate_initial_segment_length"] == 3
    assert row["candidate_initial_segment_pattern"] == "leadin_plus_5x40"
    assert row["candidate_task_sequence_complete"]
    assert sum(t["candidate_initial_segment_event"] for t in trials) == 3
    assert sum(not t["candidate_initial_segment_event"] for t in trials) == 200
