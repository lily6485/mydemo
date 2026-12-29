import csv
import json

from scripts.audit_bids_events import summarize_events


def _write_events(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["onset", "duration", "sample", "value"],
            delimiter="\t",
        )
        writer.writeheader()
        for index, value in enumerate(values):
            writer.writerow({
                "onset": index * 1.5,
                "duration": 0.0,
                "sample": index * 750,
                "value": value,
            })
    sidecar = path.with_name(path.name.replace("_events.tsv", "_eeg.json"))
    sidecar.write_text(json.dumps({"SamplingFrequency": 500}), encoding="utf-8")


def test_pursue_keeps_numeric_categories_and_never_assigns_letters(tmp_path):
    events = tmp_path / "sub-1001" / "eeg" / "sub-1001_task-VisualOddball_events.tsv"
    _write_events(events, ["11", "12", "21", "22", "201", "202", "1", "221"])

    audit, counts, sidecar, trials = summarize_events(events, "pursue")
    assert len(trials) == 4
    first, second = trials[0], trials[1]
    assert first["diagonal_code_target_status"] == "rare_target"
    assert second["diagonal_code_target_status"] == "frequent_nontarget"
    assert first["designated_target_category_index"] == "1"
    assert first["physical_stimulus_category_index"] == "1"
    assert second["designated_target_category_index"] == "1"
    assert second["physical_stimulus_category_index"] == "2"
    assert first["designated_target_letter"] == ""
    assert first["physical_stimulus_letter"] == ""
    assert first["letter_mapping_provenance"] == ""
    assert "literal_A_to_E_unverified" in first["category_mapping_provenance"]
    assert counts["201"] == 1 and counts["202"] == 1
    assert counts["1"] == 1 and counts["221"] == 1
    assert sidecar is not None


def test_erp_core_retains_documented_A_to_E_mapping(tmp_path):
    events = tmp_path / "sub-001" / "eeg" / "sub-001_task-P3_events.tsv"
    _write_events(events, ["11", "12", "22", "55"])

    _, _, _, trials = summarize_events(events, "erp_core")
    assert trials[0]["designated_target_letter"] == "A"
    assert trials[0]["physical_stimulus_letter"] == "A"
    assert trials[1]["designated_target_letter"] == "A"
    assert trials[1]["physical_stimulus_letter"] == "B"
    assert trials[0]["letter_mapping_provenance"] == "ERP_CORE_task_P3_events_json"
