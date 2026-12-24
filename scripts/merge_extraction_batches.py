#!/usr/bin/env python3
"""Merge independently completed participant extraction batches safely."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def read_csv_if_present(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    seen_participants: set[str] = set()
    feature_frames: list[pd.DataFrame] = []
    failure_frames: list[pd.DataFrame] = []
    batch_records: list[dict[str, object]] = []

    for batch_dir in args.batch_dirs:
        manifest_path = batch_dir / "batch_manifest.json"
        summary_path = batch_dir / "extraction_summary.json"
        if not manifest_path.exists() or not summary_path.exists():
            raise FileNotFoundError(f"Incomplete batch directory: {batch_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        participants = [str(x) for x in manifest["participant_ids"]]
        overlap = seen_participants.intersection(participants)
        if overlap:
            raise ValueError(f"Participants occur in multiple batches: {sorted(overlap)}")
        seen_participants.update(participants)

        features = read_csv_if_present(batch_dir / "split_level_features.csv")
        failures = read_csv_if_present(batch_dir / "extraction_failures.csv")
        if not features.empty:
            if "participant_id" not in features:
                raise ValueError(f"Feature table lacks participant_id: {batch_dir}")
            unexpected = set(features["participant_id"].astype(str)) - set(participants)
            if unexpected:
                raise ValueError(f"Feature rows outside batch manifest: {sorted(unexpected)}")
            feature_frames.append(features)
        if not failures.empty:
            if "participant_id" not in failures:
                raise ValueError(f"Failure table lacks participant_id: {batch_dir}")
            unexpected = set(failures["participant_id"].astype(str)) - set(participants)
            if unexpected:
                raise ValueError(f"Failure rows outside batch manifest: {sorted(unexpected)}")
            failure_frames.append(failures)
        batch_records.append({"directory": str(batch_dir), "summary": summary})

    merged_features = pd.concat(feature_frames, ignore_index=True) if feature_frames else pd.DataFrame()
    merged_failures = pd.concat(failure_frames, ignore_index=True) if failure_frames else pd.DataFrame()
    if not merged_features.empty and merged_features.duplicated(
        ["participant_id", "split_scheme", "source_half"]
    ).any():
        raise ValueError("Merged feature table contains duplicate participant/split/half rows")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_features.to_csv(args.out_dir / "split_level_features.csv", index=False)
    merged_failures.to_csv(args.out_dir / "extraction_failures.csv", index=False)
    report = {
        "n_batches_merged": len(batch_records),
        "n_participants_in_manifests": len(seen_participants),
        "n_participants_with_features": int(merged_features["participant_id"].nunique()) if not merged_features.empty else 0,
        "n_feature_rows": len(merged_features),
        "n_failures_or_deferred_rows": len(merged_failures),
        "participant_ids": sorted(seen_participants),
        "confirmatory_model_ready": False,
        "status": "merged_exploratory_batch_outputs_only",
        "batch_summaries": batch_records,
        "warning": "Merging batches does not satisfy preprocessing, manual QC, or outer-training-fold template gates.",
    }
    (args.out_dir / "merge_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
