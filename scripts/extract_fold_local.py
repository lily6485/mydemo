#!/usr/bin/env python3
"""Run provisional EEG extraction under each outer-fold channel template.

The shared extractor applies average reference and spherical-spline CSD, but
this runner does not retrieve resting QC or reproduce AMICA/manual artifact
review. Its outputs are not confirmatory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cogsci_network_stability.events import item_metadata
from cogsci_network_stability.fold_local_extraction import run_fold_local_extraction
from extract_connectivity import one_file, process_subject


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--participant-ids", nargs="*", default=None)
    parser.add_argument("--min-common-epochs", type=int, required=True)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-channels", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument("--include-eight-block", action="store_true")
    parser.add_argument("--allow-raw-provisional", action="store_true")
    args = parser.parse_args()
    if not args.allow_raw_provisional:
        parser.error("Only provisional raw-filter extraction is supported; pass --allow-raw-provisional.")

    participants = pd.read_csv(args.bids_root / "participants.tsv", sep="\t", dtype=str)
    candidates = participants.loc[participants.EEG_excluded.str.lower() != "yes", "participant_id"].tolist()
    if args.participant_ids:
        unknown = set(args.participant_ids) - set(candidates)
        if unknown:
            raise ValueError(f"Not EEG eligible: {sorted(unknown)}")
        candidates = args.participant_ids

    # Primary cohort: nine blocks. Keep the known eight-block case for sensitivity.
    selected: list[str] = []
    deferred: list[dict[str, str]] = []
    for pid in candidates:
        events_path = one_file(args.bids_root / pid / "eeg", "*_task-memory_events.tsv")
        event_table = pd.read_csv(events_path, sep="\t")
        n_blocks = int(item_metadata(event_table, pid)["block"].nunique())
        if n_blocks == 8 and not args.include_eight_block:
            deferred.append({"participant_id": pid, "reason": "eight_block_sensitivity_only"})
            continue
        if n_blocks not in (8, 9):
            raise ValueError(f"{pid}: expected 8 or 9 blocks, found {n_blocks}")
        selected.append(pid)
    candidates = selected
    if len(candidates) < args.n_splits:
        raise ValueError("Too few eligible participants after block-count filtering")

    inventories: dict[str, list[str]] = {}
    for pid in candidates:
        path = one_file(args.bids_root / pid / "eeg", "*_channels.tsv")
        table = pd.read_csv(path, sep="\t", dtype=str)
        if "name" not in table:
            raise ValueError(f"{pid}: channels.tsv has no name column")
        names = (
            table.loc[table["type"].str.upper() == "EEG", "name"].dropna().tolist()
            if "type" in table else table["name"].dropna().tolist()
        )
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{pid}: invalid EEG channel inventory")
        inventories[pid] = names

    args.out_dir.mkdir(parents=True, exist_ok=True)

    def extract(pid: str, channels: tuple[str, ...], fold_id: int) -> pd.DataFrame:
        fold_dir = args.out_dir / f"outer-fold-{fold_id:02d}" / "block_networks"
        rows = process_subject(
            args.bids_root, pid, list(channels), fold_dir, args.seed,
            args.min_common_epochs, (4.0, 7.0), (1.0, 45.0),
        )
        for row in rows:
            row["channel_template_scope"] = "outer_training_fold_channel_intersection"
            row["spatial_template_scope"] = "not_implemented_channel_intersection_is_not_spatial_network_template"
            row["outer_fold_id"] = fold_id
        return pd.DataFrame(rows)

    folds = run_fold_local_extraction(
        candidates, inventories, extract, n_splits=args.n_splits,
        min_channels=args.min_channels,
    )
    manifest = {
        "n_participants": len(candidates), "n_outer_folds": len(folds),
        "folds": [], "deferred_participants": deferred, "confirmatory_model_ready": False,
        "feature_extraction_scope": "fold_local_channel_intersection_only",
        "spatial_network_template": "not_implemented",
        "preprocessing": "1-45 Hz filter, average reference, source-paper epoch window, and spherical-spline CSD; AMICA/manual artifact review and resting QC not included",
        "reason_not_confirmatory": "Fold-local channel harmonization and partial source preprocessing are implemented, but AMICA/manual artifact review and resting QC are absent; sensor-coordinate templates are not learned spatial filters or network topologies.",
    }
    for fold in folds:
        path = args.out_dir / f"outer-fold-{fold.fold_id:02d}" / "fold_features.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        fold.features.to_csv(path, index=False)
        manifest["folds"].append({
            "fold_id": fold.fold_id,
            "training_participants": list(fold.training_participants),
            "heldout_participants": list(fold.heldout_participants),
            "channels": list(fold.template.channels),
            "upper_triangle_edge_count": len(fold.template.edge_pairs),
            "upper_triangle_edge_order": [list(edge) for edge in fold.template.edge_pairs],
            "features_file": str(path.relative_to(args.out_dir)),
        })
    (args.out_dir / "fold_extraction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
