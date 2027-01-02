#!/usr/bin/env python3
"""Synthetic MNE Infomax counter diagnostic 20; contains no EEG data."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import mne
import numpy as np


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(self.format(record))


def run(cap: int, data: np.ndarray, seed: int) -> dict:
    handler = Capture()
    logger = mne.utils.logger
    logger.addHandler(handler)
    try:
        weights, reported = mne.preprocessing.infomax(
            data,
            extended=True,
            max_iter=cap,
            random_state=seed,
            return_n_iter=True,
            verbose=True,
        )
    finally:
        logger.removeHandler(handler)
    steps = [
        int(match.group(1))
        for message in handler.messages
        if (match := re.search(r"step\s+(\d+)\s+-", message))
    ]
    return {
        "max_iter": int(cap),
        "reported_n_iter": int(reported),
        "logged_step_count": len(steps),
        "last_logged_step": steps[-1] if steps else None,
        "weights_sha256": hashlib.sha256(
            np.ascontiguousarray(weights).tobytes()
        ).hexdigest(),
        "weights": weights,
    }


def main():
    if mne.__version__ != "1.13.2":
        raise RuntimeError(f"Expected MNE 1.13.2, got {mne.__version__}")
    # Deterministic synthetic whitened data only; no participant data.
    data = np.random.default_rng(0).standard_normal((3000, 6))
    seed = 123
    low = run(500, data, seed)
    high = run(2000, data, seed)
    same_weights = low["weights"].tobytes() == high["weights"].tobytes()
    for result in (low, high):
        result.pop("weights")
    report = {
        "experiment_name": "PURSUE MNE Infomax iteration-counter diagnostic 20",
        "status": "PASS",
        "mne_version": mne.__version__,
        "data": "synthetic standard-normal matrix, 3000 samples x 6 channels",
        "random_state": seed,
        "conditions": [low, high],
        "weights_byte_identical_across_caps": same_weights,
        "interpretation": (
            "The logged per-iteration steps are the observed loop iterations. "
            "If reported_n_iter equals max_iter while logged_step_count is lower, "
            "MNE's returned counter is a termination sentinel for early stopping, "
            "not the actual number of executed iterations."
        ),
        "contains_eeg": False,
        "contains_participant_data": False,
    }
    Path("mne_infomax_counter_diagnostic_20.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2), flush=True)
    if not same_weights:
        raise SystemExit("Synthetic matched-cap weights were not identical")
    if any(x["logged_step_count"] >= x["max_iter"] for x in (low, high)):
        raise SystemExit("Expected the synthetic case to early-stop below both caps")
    if low["reported_n_iter"] != 500 or high["reported_n_iter"] != 2000:
        raise SystemExit("Expected reported counter to equal configured cap")
    if low["logged_step_count"] != high["logged_step_count"]:
        raise SystemExit("Expected identical actual logged steps across caps")


if __name__ == "__main__":
    main()
