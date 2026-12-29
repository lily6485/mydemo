#!/usr/bin/env python3
"""Audit PURSUE scalp-channel layouts from public BIDS metadata only.

Downloads only the 286 small channels.tsv files to an ephemeral runner.
No EEG signal, participant table, subject-level result, or artifact is uploaded.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import requests

INDEX_URL = "https://zarr.nemar.org/on007056/zarr/index.json"
DATA_BASE = "https://data.nemar.org/on007056/v1.0.0"
SOURCE_COMMIT = "e23b1711983de2561c7dc40cc2736ed346a8d651"
EOG = {"heogl", "heogr", "veogl"}


def canonical(value: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", str(value).casefold())
    return {
        "mastoidl": "tp9", "mastoidleft": "tp9", "leftmastoid": "tp9",
        "mastoidr": "tp10", "mastoidright": "tp10", "rightmastoid": "tp10",
    }.get(key, key)


def main():
    session = requests.Session()
    session.headers["User-Agent"] = "CogSci2027-PURSUE-channel-layout-audit/1.0"
    response = session.get(INDEX_URL, timeout=(20, 120))
    response.raise_for_status()
    index = response.json()
    if index.get("source_commit") != SOURCE_COMMIT:
        raise RuntimeError(f"Dataset source commit mismatch: {index.get('source_commit')}")
    stores = sorted(index.get("stores", []), key=lambda x: str(x.get("path", "")))
    if len(stores) != 286:
        raise RuntimeError(f"Expected 286 indexed stores; found {len(stores)}")

    channel_sets = []
    label_counts = Counter()
    failures = 0
    with tempfile.TemporaryDirectory(prefix="pursue-channel-layouts-") as tmp:
        root = Path(tmp)
        for i, store in enumerate(stores, 1):
            eeg_path = str(store["path"])
            rel = eeg_path.replace("_eeg.set", "_channels.tsv")
            dest = root / f"channels-{i:03d}.tsv"
            r = session.get(f"{DATA_BASE}/{rel}", timeout=(20, 90))
            r.raise_for_status()
            dest.write_bytes(r.content)
            with dest.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\\t"))
            if not rows:
                failures += 1
                continue
            field = "name" if "name" in rows[0] else "label" if "label" in rows[0] else None
            if field is None:
                failures += 1
                continue
            labels = {canonical(row.get(field, "")) for row in rows if row.get(field, "").strip()}
            scalp = labels - EOG - {"tp9", "tp10"}
            channel_sets.append(scalp)
            label_counts.update(scalp)

    if failures or len(channel_sets) != 286:
        raise RuntimeError(f"Channel metadata audit incomplete: {len(channel_sets)}/286; failures={failures}")

    signatures = Counter(tuple(sorted(x)) for x in channel_sets)
    intersection = set.intersection(*channel_sets)
    union = set.union(*channel_sets)
    layouts = [
        {"recording_count": count, "n_scalp_channels": len(signature),
         "scalp_channels": list(signature)}
        for signature, count in signatures.most_common()
    ]
    report = {
        "dataset": "OpenNeuro ds007056 / NEMAR on007056",
        "dataset_source_commit": SOURCE_COMMIT,
        "recordings_audited": len(channel_sets),
        "metadata_only": True,
        "raw_eeg_downloaded": False,
        "participant_level_rows_published": False,
        "unique_scalp_layouts": len(signatures),
        "layout_groups": layouts,
        "intersection_across_all_recordings": sorted(intersection),
        "intersection_channel_count": len(intersection),
        "union_across_all_recordings": sorted(union),
        "union_channel_count": len(union),
        "channel_recording_frequency": dict(sorted(label_counts.items())),
        "no_files_or_artifacts_uploaded": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
