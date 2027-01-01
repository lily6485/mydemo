from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import merge_pursue_temporal_alignment_shards as merger


def _write_shard(root: Path, start: int, reps: int, seed: int) -> None:
    root.mkdir(parents=True)
    report = {
        "experiment_name": "PURSUE within-block circular-shift temporal-alignment negative control 20",
        "n_subjects": 270,
        "n_trials": 54000,
        "replicates": reps,
        "replicate_start": start,
        "replicate_end": start + reps - 1,
        "seed": seed,
        "smoke_test": False,
        "offset_rule": "independent offsets 1..39",
    }
    (root / merger.FILES["report"]).write_text(json.dumps(report))
    observed = pd.DataFrame([
        {"family": "family", "candidate": f"candidate_{i}", "outcome": "all",
         "observed_delta_mse": float(i), "n_valid_subjects": 270}
        for i in range(39)
    ])
    observed.to_csv(root / merger.FILES["observed"], sep="\t", index=False)
    null = pd.DataFrame([
        {"replicate": rep, "family": "family", "candidate": f"candidate_{i}",
         "outcome": "all", "shifted_delta_mse": float(i) + rep / 100,
         "n_valid_subjects": 270}
        for rep in range(start, start + reps) for i in range(39)
    ])
    null.to_csv(root / merger.FILES["null"], sep="\t", index=False)
    offsets = pd.DataFrame([
        {"family": "family", "candidate": "candidate_0", "offset": 1, "count": reps * 270}
    ])
    offsets.to_csv(root / merger.FILES["offsets"], sep="\t", index=False)


def test_merge_requires_exact_nonoverlapping_replicate_coverage(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    _write_shard(inputs / "shard-a", 1, 2, 101)
    _write_shard(inputs / "shard-b", 3, 2, 102)
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "merge", "--input-dir", str(inputs), "--output-dir", str(output),
        "--expected-replicates", "4",
    ])
    merger.main()
    report = json.loads((output / merger.FILES["report"]).read_text())
    summary = pd.read_csv(output / "pursue_circular_shift_summary.tsv", sep="\t")
    null = pd.read_csv(output / merger.FILES["null"], sep="\t")
    assert report["status"] == "PASS"
    assert report["replicate_ids"] == [1, 4]
    assert report["n_shards"] == 2
    assert len(summary) == 39 and summary.n_shift_replicates.eq(4).all()
    assert len(null) == 156


def test_merge_rejects_missing_replicate_range(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    _write_shard(inputs / "shard-a", 1, 2, 101)
    _write_shard(inputs / "shard-b", 4, 1, 102)
    monkeypatch.setattr(sys, "argv", [
        "merge", "--input-dir", str(inputs), "--output-dir", str(tmp_path / "out"),
        "--expected-replicates", "4",
    ])
    with pytest.raises(ValueError, match="coverage gap/overlap"):
        merger.main()



def test_merge_accepts_runner_float_jitter_and_averages_observed(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    _write_shard(inputs / "shard-a", 1, 2, 101)
    _write_shard(inputs / "shard-b", 3, 2, 102)
    observed_path = inputs / "shard-b" / merger.FILES["observed"]
    observed = pd.read_csv(observed_path, sep="\\t")
    observed["observed_delta_mse"] += 1e-10
    observed.to_csv(observed_path, sep="\\t", index=False)

    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "merge", "--input-dir", str(inputs), "--output-dir", str(output),
        "--expected-replicates", "4",
    ])
    merger.main()

    merged = pd.read_csv(output / merger.FILES["observed"], sep="\\t")
    report = json.loads((output / merger.FILES["report"]).read_text())
    assert merged.observed_delta_mse.iloc[0] == pytest.approx(5e-11, abs=1e-15)
    assert report["merge_validation"]["observed_loso_atol"] == 1e-8
    assert report["merge_validation"]["max_observed_loso_abs_difference"] == pytest.approx(1e-10)
