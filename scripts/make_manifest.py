#!/usr/bin/env python3
"""Write a versioned file manifest and SHA-256 hashes for a local BIDS snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dataset-version", default="1.0.6")
    parser.add_argument("--hash-large-files", action="store_true", help="Hash all files, including large .fdt files")
    args = parser.parse_args()

    if not (args.bids_root / "dataset_description.json").exists():
        raise FileNotFoundError(f"Not a BIDS root: {args.bids_root}")
    records = []
    for path in sorted(p for p in args.bids_root.rglob("*") if p.is_file()):
        rel = path.relative_to(args.bids_root).as_posix()
        size = path.stat().st_size
        should_hash = args.hash_large_files or size < 250 * 1024 * 1024
        records.append(
            {
                "path": rel,
                "size_bytes": size,
                "sha256": sha256_file(path) if should_hash else None,
                "hash_skipped_large_file": not should_hash,
            }
        )
    manifest = {
        "dataset": "OpenNeuro ds003838",
        "version": args.dataset_version,
        "dataset_doi": f"10.18112/openneuro.ds003838.v{args.dataset_version}",
        "manifest_created_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(args.bids_root.resolve()),
        "n_files": len(records),
        "total_size_bytes": sum(x["size_bytes"] for x in records),
        "hash_policy": "all files" if args.hash_large_files else "files <250 MiB; larger files listed without hashes",
        "files": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
