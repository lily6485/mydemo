#!/usr/bin/env python3
"""Fetch only lightweight BIDS inputs needed by the blueprint's dataset audit.

The EEGLAB .set payload is deliberately NOT fetched. Its DataLad pointer is
checked by audit_bids.py, but the waveform itself is not needed to reconstruct
events, trial blocks, event-code maps, and behavior score alignment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_audit_paths(root: Path) -> tuple[list[str], dict[str, list[str]]]:
    participants_path = root / "participants.tsv"
    if not participants_path.is_file():
        raise FileNotFoundError(participants_path)
    participants = pd.read_csv(participants_path, sep="\t", dtype=str)
    required = {"participant_id", "EEG_excluded"}
    if not required.issubset(participants.columns):
        raise ValueError(f"participants.tsv must contain {sorted(required)}")

    candidate_ids = participants.loc[
        participants["EEG_excluded"].fillna("").str.lower() != "yes",
        "participant_id",
    ].astype(str).tolist()
    paths_by_subject: dict[str, list[str]] = {}
    all_paths: list[str] = []
    for participant_id in candidate_ids:
        eeg_dir = root / participant_id / "eeg"
        beh_dir = root / participant_id / "beh"
        patterns = (
            (eeg_dir, "*_task-memory_events.tsv"),
            (eeg_dir, "*_task-memory_events.json"),
            (eeg_dir, "*_task-memory_eeg.json"),
            (beh_dir, "*_task-memory_beh.tsv"),
        )
        subject_paths: list[str] = []
        for folder, pattern in patterns:
            matches = sorted(folder.glob(pattern))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"{participant_id}: expected exactly one {pattern}, found {len(matches)}"
                )
            relpath = str(matches[0].relative_to(root))
            subject_paths.append(relpath)
            all_paths.append(relpath)

        # The raw EEGLAB pointer is checked later but deliberately omitted here.
        set_files = sorted(eeg_dir.glob("*_task-memory_eeg.set"))
        if len(set_files) != 1:
            raise FileNotFoundError(
                f"{participant_id}: expected exactly one memory EEG .set pointer, found {len(set_files)}"
            )
        if not (set_files[0].is_symlink() or set_files[0].is_file()):
            raise FileNotFoundError(f"{participant_id}: EEG .set pointer does not exist")
        paths_by_subject[participant_id] = subject_paths

    if len(all_paths) != len(set(all_paths)):
        raise ValueError("Duplicate BIDS audit input paths detected")
    return all_paths, paths_by_subject


def fetch_audit_inputs(root: Path, output_dir: Path) -> dict[str, object]:
    root = root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = subprocess.run(
        ["git", "describe", "--tags", "--exact-match"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if tag != "1.0.6":
        raise ValueError(f"Expected ds003838 tag 1.0.6, found {tag!r}")

    paths, subjects = build_audit_paths(root)
    if paths:
        subprocess.run(["datalad", "get", "-J", "4", *paths], cwd=root, check=True)

    files: dict[str, dict[str, object]] = {}
    for relpath in paths:
        path = root / relpath
        if not path.is_file():
            raise FileNotFoundError(f"DataLad did not materialize audit input {relpath}")
        files[relpath] = {
            "sha256": sha256(path),
            "size_bytes": int(path.stat().st_size),
        }

    manifest = {
        "dataset_tag": tag,
        "dataset_git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            text=True, capture_output=True,
        ).stdout.strip(),
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "eligible_subject_count": len(subjects),
        "eligible_subject_ids": list(subjects),
        "files_fetched_count": len(files),
        "files": files,
        "raw_eeg_payloads_fetched": False,
        "raw_eeg_pointer_policy": "verify path exists; do not datalad-get .set or .fdt",
    }
    out = output_dir / "audit_input_fetch_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(fetch_audit_inputs(args.bids_root, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
