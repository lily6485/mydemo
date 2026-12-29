#!/usr/bin/env python3
"""Metadata-only diagnosis of PURSUE sub-1083 channel labels.

Downloads one public CC0 recording to the ephemeral runner, reads only the
EEGLAB header and BIDS channels.tsv, and prints channel-name inventories.
No EEG samples, raw files, subject-level results, or artifacts are published.
"""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import mne
import pandas as pd
import requests

INDEX_URL = "https://zarr.nemar.org/on007056/zarr/index.json"
DATA_BASE = "https://data.nemar.org/on007056/v1.0.0"
SOURCE_COMMIT = "e23b1711983de2561c7dc40cc2736ed346a8d651"
SUBJECT = "sub-1083"


def canonical(value: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", str(value).casefold())
    return {
        "mastoidl": "tp9", "mastoidleft": "tp9", "leftmastoid": "tp9",
        "mastoidr": "tp10", "mastoidright": "tp10", "rightmastoid": "tp10",
    }.get(key, key)


def download(session: requests.Session, relative: str, dest: Path, optional=False):
    response = session.get(f"{DATA_BASE}/{relative}", stream=True,
                           timeout=(30, 180), allow_redirects=True)
    if optional and response.status_code == 404:
        return None
    response.raise_for_status()
    h = hashlib.sha256()
    with dest.open("wb") as out:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                out.write(chunk)
                h.update(chunk)
    return {"bytes": dest.stat().st_size, "sha256": h.hexdigest()}


def main():
    session = requests.Session()
    session.headers["User-Agent"] = "CogSci2027-channel-inventory-diagnostic/1.0"
    index = session.get(INDEX_URL, timeout=(20, 120))
    index.raise_for_status()
    data = index.json()
    if data.get("source_commit") != SOURCE_COMMIT:
        raise RuntimeError(f"Dataset source commit mismatch: {data.get('source_commit')}")
    stores = [s for s in data.get("stores", [])
              if str(s.get("path", "")).startswith(SUBJECT + "/")]
    if len(stores) != 1:
        raise RuntimeError(f"Expected exactly one {SUBJECT} store; found {len(stores)}")
    eeg_rel = stores[0]["path"]
    channels_rel = eeg_rel.replace("_eeg.set", "_channels.tsv")
    sidecar_rel = eeg_rel.replace("_eeg.set", "_eeg.json")
    fdt_rel = eeg_rel[:-4] + ".fdt"

    with tempfile.TemporaryDirectory(prefix="pursue-channel-diagnostic-") as tmp:
        root = Path(tmp)
        set_path = root / Path(eeg_rel).name
        channels_path = root / Path(channels_rel).name
        sidecar_path = root / Path(sidecar_rel).name
        files = {
            "set": download(session, eeg_rel, set_path),
            "channels_tsv": download(session, channels_rel, channels_path),
            "eeg_json": download(session, sidecar_rel, sidecar_path),
            "fdt": download(session, fdt_rel, root / Path(fdt_rel).name, optional=True),
        }
        channels = pd.read_csv(channels_path, sep="\\t", dtype=str).fillna("")
        label_col = "name" if "name" in channels.columns else "label"
        bids_labels = channels[label_col].astype(str).tolist()
        raw = mne.io.read_raw_eeglab(set_path, preload=False, verbose="ERROR")
        raw_labels = list(raw.ch_names)
        raw_keys = {canonical(x) for x in raw_labels}
        bids_keys = {canonical(x) for x in bids_labels}
        report = {
            "dataset": "OpenNeuro ds007056 / NEMAR on007056",
            "dataset_source_commit": SOURCE_COMMIT,
            "subject": SUBJECT,
            "eeg_path": eeg_rel,
            "files_downloaded_to_ephemeral_runner_only": files,
            "sampling_frequency_hz": float(raw.info["sfreq"]),
            "raw_channel_count": len(raw_labels),
            "bids_channel_count": len(bids_labels),
            "raw_eeglab_labels": raw_labels,
            "bids_channel_labels": bids_labels,
            "missing_bids_labels_in_raw_after_documented_aliases":
                sorted(bids_keys - raw_keys),
            "raw_labels_not_in_bids_after_documented_aliases":
                sorted(raw_keys - bids_keys),
            "fc3_in_raw": "FC3" in raw_keys,
            "fc3_in_bids": "FC3" in bids_keys,
            "no_signal_samples_read": True,
            "no_files_or_artifacts_uploaded": True,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        raw.close()


if __name__ == "__main__":
    main()
