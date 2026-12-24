#!/usr/bin/env python3
"""Summarize OOF split-half stability consistency with participant bootstrap CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from cogsci_network_stability.fold_local_modeling import summarize_split_half_reliability


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-root", required=True, type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument("--output-prefix", default="split_half_reliability")
    args = parser.parse_args()

    manifest_path = args.features_root / "subject_major_manifest.json"
    if not manifest_path.is_file():
        parser.error(f"Missing extraction manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold_tables: dict[int, pd.DataFrame] = {}
    for feature_path in sorted(args.features_root.glob("outer-fold-*/fold_features.csv")):
        fold_id = int(feature_path.parent.name.rsplit("-", 1)[1])
        fold_tables[fold_id] = pd.read_csv(feature_path)
    if not fold_tables:
        parser.error("No outer-fold feature tables found")
    summary = summarize_split_half_reliability(
        fold_tables, n_boot=args.n_bootstrap, seed=args.seed
    )
    summary.insert(0, "dataset_snapshot", manifest.get("dataset_snapshot"))
    summary.insert(1, "analysis_git_commit", manifest.get("analysis_git_commit"))
    summary.insert(2, "confirmatory_model_ready", manifest.get("confirmatory_model_ready"))
    csv_path = args.features_root / f"{args.output_prefix}.csv"
    json_path = args.features_root / f"{args.output_prefix}.json"
    summary.to_csv(csv_path, index=False)
    payload = {
        "dataset_snapshot": manifest.get("dataset_snapshot"),
        "analysis_git_commit": manifest.get("analysis_git_commit"),
        "confirmatory_model_ready": manifest.get("confirmatory_model_ready"),
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "rows_used": "outer-heldout-only; one fold per participant",
        "results": summary.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "json": str(json_path),
                      "n_reliability_estimates": len(summary),
                      "n_participants": int(summary.n_participants.min())}, indent=2))


if __name__ == "__main__":
    main()
