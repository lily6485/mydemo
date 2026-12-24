from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.validate_primary_amica_cohort import validate_roster


def build_roster() -> dict:
    primary = [
        "sub-032","sub-033","sub-034","sub-035","sub-036",
        *[f"sub-{i:03d}" for i in range(38,66)],
        *[f"sub-{i:03d}" for i in range(67,94)],
        *[f"sub-{i:03d}" for i in range(95,99)],
    ]
    assert len(primary) == 64
    return {
        "dataset_git_commit": "2b2929557878cbd1278c7ef5281f6f875b74152a",
        "primary_participants": primary,
        "sensitivity_only_participants": ["sub-094"],
        "primary_block_count": 9,
        "sensitivity_rule": "sub-094 has 8 complete blocks; excluded from primary 9-block cohort",
        "dataset_audit_trial_manifest_sha256": "1fb1d605417fff6309882744b207f2fa3390fe2121db8aef4b8e24ca0ef3d775",
    }


def write_inputs(tmp_path: Path, roster: dict):
    frozen = build_roster()
    candidates = frozen["primary_participants"] + frozen["sensitivity_only_participants"]
    path = tmp_path / "participants.tsv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["participant_id", "EEG_excluded"], delimiter="\t")
        writer.writeheader()
        for pid in candidates:
            writer.writerow({"participant_id": pid, "EEG_excluded": "no"})
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps(roster))
    return path, roster_path


def test_freezes_64_primary_and_one_sensitivity_participant(tmp_path):
    roster = build_roster()
    participants, manifest = write_inputs(tmp_path, roster)
    result = validate_roster(participants, manifest)
    assert result["eeg_eligible_candidate_count"] == 65
    assert result["primary_participant_count"] == 64
    assert result["sensitivity_only_participants"] == ["sub-094"]
    assert "sub-094" not in result["primary_participants"]
    assert result["raw_eeg_payload_fetched"] is False
    assert result["network_features_computed"] is False


def test_rejects_sub094_in_primary(tmp_path):
    roster = build_roster()
    roster["primary_participants"][0] = "sub-094"
    participants, manifest = write_inputs(tmp_path, roster)
    with pytest.raises(ValueError, match="duplicate participant|overlap|exactly cover|sub-094"):
        validate_roster(participants, manifest)


def test_rejects_candidate_not_in_frozen_roster(tmp_path):
    roster = build_roster()
    participants, manifest = write_inputs(tmp_path, roster)
    with participants.open("a") as stream:
        stream.write("sub-099\tno\n")
    with pytest.raises(ValueError, match="exactly 65"):
        validate_roster(participants, manifest)


def test_rejects_nonpinned_audit_hash(tmp_path):
    roster = build_roster()
    roster["dataset_audit_trial_manifest_sha256"] = "0" * 64
    participants, manifest = write_inputs(tmp_path, roster)
    with pytest.raises(ValueError, match="completed pinned event/trial audit"):
        validate_roster(participants, manifest)
