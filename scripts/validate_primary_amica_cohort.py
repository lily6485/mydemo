#!/usr/bin/env python3
"""Validate the frozen primary/sensitivity AMICA roster against BIDS metadata.

This is roster validation only. The nine-vs-eight complete-block designation
comes from the pinned completed event/trial audit referenced by the manifest;
participants.tsv alone does not encode complete EEG task blocks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_roster(participants_tsv: Path, roster_json: Path) -> dict[str, Any]:
    roster = json.loads(roster_json.read_text(encoding="utf-8"))
    with participants_tsv.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or "participant_id" not in rows[0] or "EEG_excluded" not in rows[0]:
        raise ValueError("participants.tsv lacks participant_id or EEG_excluded")
    source_ids = [str(row["participant_id"]).strip() for row in rows]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("participants.tsv contains duplicate participant IDs")
    if any(not re.fullmatch(r"sub-\d{3}", participant) for participant in source_ids):
        raise ValueError("participants.tsv contains an invalid BIDS participant ID")
    candidates = [
        str(row["participant_id"]).strip()
        for row in rows
        if str(row.get("EEG_excluded", "")).strip().lower() != "yes"
    ]
    primary = [str(x) for x in roster.get("primary_participants", [])]
    sensitivity = [str(x) for x in roster.get("sensitivity_only_participants", [])]
    if len(candidates) != 65 or len(set(candidates)) != 65:
        raise ValueError("Pinned BIDS snapshot must have exactly 65 unique EEG candidates")
    if len(primary) != 64 or len(set(primary)) != 64:
        raise ValueError("Primary AMICA roster must contain exactly 64 unique participants")
    if len(sensitivity) != 1 or len(set(sensitivity)) != 1:
        raise ValueError("Exactly one sensitivity-only participant is expected")
    if "sub-094" in primary:
        raise ValueError("sub-094 must never enter the primary 64-participant cohort")
    if set(primary) & set(sensitivity):
        raise ValueError("Primary and sensitivity participant sets overlap")
    if set(primary) | set(sensitivity) != set(candidates):
        missing = sorted(set(candidates) - (set(primary) | set(sensitivity)))
        extra = sorted((set(primary) | set(sensitivity)) - set(candidates))
        raise ValueError(f"Roster does not exactly cover EEG candidates; missing={missing}, extra={extra}")
    if sensitivity != ["sub-094"]:
        raise ValueError("sub-094 must remain sensitivity-only")
    if "sub-094" in primary:
        raise ValueError("sub-094 must never enter the primary 64-participant cohort")
    if roster.get("dataset_git_commit") != "2b2929557878cbd1278c7ef5281f6f875b74152a":
        raise ValueError("Roster is not pinned to the frozen ds003838 source commit")
    if roster.get("primary_block_count") != 9:
        raise ValueError("Primary roster must be based on nine complete blocks")
    if roster.get("sensitivity_rule") != "sub-094 has 8 complete blocks; excluded from primary 9-block cohort":
        raise ValueError("Sensitivity-only complete-block rule differs from the frozen audit")
    if roster.get("dataset_audit_trial_manifest_sha256") != "1fb1d605417fff6309882744b207f2fa3390fe2121db8aef4b8e24ca0ef3d775":
        raise ValueError("Roster does not cite the completed pinned event/trial audit")
    return {
        "status": "primary_amica_roster_validated",
        "dataset_git_commit": roster["dataset_git_commit"],
        "participants_tsv_sha256": sha256(participants_tsv),
        "roster_json_sha256": sha256(roster_json),
        "eeg_eligible_candidate_count": len(candidates),
        "primary_participant_count": len(primary),
        "sensitivity_only_participant_count": len(sensitivity),
        "sensitivity_only_participants": sensitivity,
        "primary_participants": primary,
        "primary_block_count": 9,
        "sensitivity_block_count": 8,
        "event_trial_audit_sha256": roster["dataset_audit_trial_manifest_sha256"],
        "raw_eeg_payload_fetched": False,
        "amica_fits_computed": False,
        "network_features_computed": False,
        "network_prediction_computed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participants-tsv", required=True, type=Path)
    parser.add_argument("--roster-json", required=True, type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    result = validate_roster(args.participants_tsv, args.roster_json)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
