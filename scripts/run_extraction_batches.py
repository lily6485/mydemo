#!/usr/bin/env python3
"""Run participant-level extraction in deterministic, restartable batches."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from cogsci_network_stability.batching import participant_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--channel-template", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=13)
    parser.add_argument("--batch-index", type=int, default=None, help="Run only this zero-based batch; omit to run all batches")
    parser.add_argument("--min-common-epochs", required=True, type=int)
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument("--theta-low", type=float, default=4.0)
    parser.add_argument("--theta-high", type=float, default=7.0)
    parser.add_argument("--l-freq", type=float, default=1.0)
    parser.add_argument("--h-freq", type=float, default=45.0)
    parser.add_argument("--include-eight-block", action="store_true")
    parser.add_argument("--allow-raw-provisional", action="store_true")
    args = parser.parse_args()

    participants_file = args.bids_root / "participants.tsv"
    participants = pd.read_csv(participants_file, sep="\t", dtype=str)
    candidates = participants.loc[
        participants["EEG_excluded"].str.lower() != "yes", "participant_id"
    ].tolist()
    if args.batch_index is None:
        if args.batch_size < 1:
            parser.error("--batch-size must be >= 1")
        indices = range((len(candidates) + args.batch_size - 1) // args.batch_size)
    else:
        indices = [args.batch_index]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    extractor = Path(__file__).with_name("extract_connectivity.py")
    for batch_index in indices:
        batch_ids, n_batches = participant_batch(candidates, args.batch_size, batch_index)
        batch_dir = args.out_dir / f"batch-{batch_index + 1:03d}-of-{n_batches:03d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "participant_ids": batch_ids,
            "batch": {
                "batch_index_zero_based": batch_index,
                "batch_number_one_based": batch_index + 1,
                "n_batches": n_batches,
                "batch_size_requested": args.batch_size,
            },
        }
        manifest_path = batch_dir / "batch_manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if previous != manifest:
                raise ValueError(f"Batch assignment changed since previous run: {batch_dir}")
        else:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        command = [
            sys.executable, str(extractor),
            "--bids-root", str(args.bids_root),
            "--channel-template", str(args.channel_template),
            "--out-dir", str(batch_dir),
            "--participant-ids", *batch_ids,
            "--seed", str(args.seed),
            "--min-common-epochs", str(args.min_common_epochs),
            "--theta-low", str(args.theta_low),
            "--theta-high", str(args.theta_high),
            "--l-freq", str(args.l_freq),
            "--h-freq", str(args.h_freq),
        ]
        if args.include_eight_block:
            command.append("--include-eight-block")
        if args.allow_raw_provisional:
            command.append("--allow-raw-provisional")
        print(f"Starting batch {batch_index + 1}/{n_batches}: {', '.join(batch_ids)}", flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
