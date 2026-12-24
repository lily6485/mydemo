#!/usr/bin/env python3
"""Create a development-only full-cohort channel intersection from BIDS metadata.

This output is not suitable for confirmatory subject-held-out prediction: a
fold-specific template must be derived from outer-training participants only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    participants = pd.read_csv(args.bids_root / "participants.tsv", sep="\t", dtype=str)
    eligible = participants.loc[participants["EEG_excluded"].str.lower() != "yes", "participant_id"].tolist()
    channel_lists: dict[str, list[str]] = {}
    for participant_id in eligible:
        eeg_dir = args.bids_root / participant_id / "eeg"
        hits = sorted(eeg_dir.glob("*_task-memory_channels.tsv"))
        if len(hits) != 1:
            raise FileNotFoundError(f"{participant_id}: expected one *_task-memory_channels.tsv, found {len(hits)}")
        frame = pd.read_csv(hits[0], sep="\t")
        if not {"name", "type"}.issubset(frame.columns):
            raise ValueError(f"{hits[0]} does not contain name/type columns")
        names = frame.loc[frame["type"].str.upper() == "EEG", "name"].astype(str).tolist()
        if len(names) != len(set(names)):
            raise ValueError(f"{participant_id}: duplicate EEG channel name")
        channel_lists[participant_id] = names

    first_id = eligible[0]
    common = [name for name in channel_lists[first_id] if all(name in x for x in channel_lists.values())]
    if len(common) < 8:
        raise RuntimeError(f"Only {len(common)} common EEG channels found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(common) + "\n", encoding="utf-8")
    metadata = {
        "participants_scanned": len(channel_lists),
        "common_channels": len(common),
        "channel_names": common,
        "channel_counts_by_participant": {k: len(v) for k, v in channel_lists.items()},
        "scope": "development_only_full_cohort_metadata_intersection",
        "confirmatory_use": False,
        "note": "Do not use as a confirmatory outer-CV template. Derive a fold-specific template from outer-training participants only; separately apply pre-specified held-out channel failure rules.",
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
