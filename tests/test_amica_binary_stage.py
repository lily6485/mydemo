from __future__ import annotations

import hashlib
import json
import os
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from scripts import run_amica_binary_stage as stage


def make_prep(fdt: Path, participant_id: str = "sub-033") -> dict:
    return {
        "dataset_git_commit": stage.DATASET_COMMIT,
        "participant_id": participant_id,
        "sampling_rate_hz": stage.SFREQ,
        "n_samples": stage.N_SAMPLES,
        "n_channels": stage.N_CHANNELS,
        "amica_input_units": "microV",
        "reference": "average EEG reference",
        "reference_channel_count": stage.N_CHANNELS,
        "downsampled": False,
        "mne_version": "1.13.2",
        "amica_input_order": (
            "Fortran column-major matrix layout (channels x samples); "
            f"one {stage.N_CHANNELS}-channel record per sample; streamed in 250000-sample blocks"
        ),
        "amica_input_bytes": stage.FDT_BYTES,
        "mne_to_amica_scale_factor": 1e6,
        "recording_duration_seconds": stage.DURATION,
        "filter": {
            "l_freq_hz": 1.0,
            "h_freq_hz": 45.0,
            "implementation": "MNE Raw.filter",
        },
        "amica_input_sha256": stage.sha256(fdt),
    }


def create_checkpoint(path: Path, input_sha: str, components: int = 2) -> None:
    path.mkdir()
    arrays = {
        "A": components * components,
        "W": components * components,
        "c": components,
        "gm": 1,
        "alpha": 3 * components,
        "mu": 3 * components,
        "sbeta": 3 * components,
        "rho": 3 * components,
        "mean": stage.N_CHANNELS,
        "S": stage.N_CHANNELS * stage.N_CHANNELS,
        "LL": 8,
    }
    for name, count in arrays.items():
        np.ones(count, dtype="<f8").tofile(path / name)
    summary = {
        "participant_id": "sub-033",
        "dataset_git_commit": stage.DATASET_COMMIT,
        "upstream_amica_commit": stage.AMICA_COMMIT,
        "full_recording": True,
        "n_samples": stage.N_SAMPLES,
        "n_channels": stage.N_CHANNELS,
        "convergence_criteria_met": False,
        "amica_input_sha256": input_sha,
        "stage_index": 1,
        "cumulative_stage_iteration_count": 8,
    }
    (path / "amica_stage_summary.json").write_text(json.dumps(summary))


def test_prepared_input_validation_supports_other_full_recording_participants(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "N_CHANNELS", 3)
    monkeypatch.setattr(stage, "N_SAMPLES", 4)
    monkeypatch.setattr(stage, "SFREQ", 1)
    monkeypatch.setattr(stage, "DURATION", 4.0)
    monkeypatch.setattr(stage, "FDT_BYTES", 3 * 4 * 4)
    fdt = tmp_path / "sub-042.fdt"
    np.arange(12, dtype="<f4").tofile(fdt)
    prep = make_prep(fdt, participant_id="sub-042")
    info = stage.validate_prepared_input(prep, fdt)
    assert info["participant_id"] == "sub-042"
    assert info["n_samples"] == 4
    assert info["n_channels"] == 3
    assert info["input_bytes"] == 48


def test_input_param_uses_actual_fortran_load_a_warmstart(tmp_path):
    param = stage.build_input_param(
        tmp_path / "input.fdt",
        tmp_path / "out",
        threads=2,
        max_iter=500,
        indir=tmp_path / "previous",
        n_components=61,
    )
    assert "load_A 1\n" in param
    assert "load_c 1\n" in param
    assert "load_gm 1\n" in param
    assert "load_alpha 1\n" in param
    assert "load_mu 1\n" in param
    assert "load_beta 1\n" in param
    assert "load_rho 1\n" in param
    assert "load_mean 1\n" in param
    assert "load_sphere 0\n" in param
    assert "do_sphere 1\n" in param
    assert "pcakeep 61\n" in param
    assert "max_iter 500\n" in param
    assert "load_comp_list 0\n" in param
    assert "load_W " not in param


def test_fresh_stage_does_not_set_warmstart_flags(tmp_path):
    param = stage.build_input_param(
        tmp_path / "input.fdt",
        tmp_path / "out",
        threads=2,
        max_iter=100,
        indir=None,
        n_components=62,
    )
    for flag in (
        "load_A", "load_c", "load_gm", "load_alpha", "load_mu",
        "load_beta", "load_rho", "load_mean", "load_sphere",
    ):
        assert f"{flag} 0\n" in param
    assert "indir " not in param


def test_checkpoint_shape_and_provenance_are_checked(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    create_checkpoint(checkpoint, "f" * 64, components=2)
    n_components, sizes = stage.expected_checkpoint_files(checkpoint, 2)
    assert n_components == 2
    assert sizes["S"] == stage.N_CHANNELS * stage.N_CHANNELS * 8
    assert sizes["A"] == 2 * 2 * 8
    (checkpoint / "mean").write_bytes(b"bad")
    with pytest.raises(ValueError, match="mean"):
        stage.expected_checkpoint_files(checkpoint, 2)


def test_checkpoint_rejects_nonconverged_provenance_mismatch(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    create_checkpoint(checkpoint, "f" * 64, components=2)
    (checkpoint / "amica_stage_summary.json").write_text(json.dumps({
        "dataset_git_commit": "wrong",
        "upstream_amica_commit": stage.AMICA_COMMIT,
        "full_recording": True,
        "convergence_criteria_met": False,
        "amica_input_sha256": "f" * 64,
        "stage_index": 1,
        "cumulative_stage_iteration_count": 8,
    }))
    with pytest.raises(ValueError, match="incompatible"):
        stage.expected_checkpoint_files(checkpoint, 2)


def test_parse_log_requires_all_thresholds_and_loaded_parameters():
    log = "\n".join([
        "min dll = 1.000000000000E-10",
        "min grad norm = 1.000000000000E-07",
        "minimum lrate = 1.000000000000E-08",
        "minimum data covariance eigenvalue = 1.000000000000E-09",
        "invsigmin = 1.000000000000E-08",
        "reading A init from: checkpoint/A",
        "reading c init from: checkpoint/c",
        "reading gm init from: checkpoint/gm",
        "reading alpha init from: checkpoint/alpha",
        "reading mu init from: checkpoint/mu",
        "reading sbeta init from: checkpoint/sbeta",
        "reading rho init from: checkpoint/rho",
        "reading mean from: checkpoint/mean",
        "getting the sphering matrix ...",
        "Exiting because norm of weight gradient less than 1.0e-7",
    ])
    converged, reason, echoes, loaded = stage.parse_log(log)
    assert converged is True
    assert reason == "gradient_norm_threshold"
    assert len(echoes) == 5
    assert loaded["mean"] is True
    assert loaded["S_loaded"] is False
    assert loaded["S_recomputed_from_same_input"] is True
    assert all(value for name, value in loaded.items() if name != "S_loaded")


def test_real_orchestration_two_stage_warmstart_with_fake_binary(tmp_path, monkeypatch):
    # Small dimensions keep this orchestration test fast. The fake executable
    # verifies paths and emits finite placeholder output; it is not an AMICA fit.
    monkeypatch.setattr(stage, "N_CHANNELS", 3)
    monkeypatch.setattr(stage, "N_SAMPLES", 4)
    monkeypatch.setattr(stage, "SFREQ", 1)
    monkeypatch.setattr(stage, "DURATION", 4.0)
    monkeypatch.setattr(stage, "FDT_BYTES", 3 * 4 * 4)
    fdt = tmp_path / "input.fdt"
    np.arange(12, dtype="<f4").tofile(fdt)
    prep = tmp_path / "prep.json"
    prep.write_text(json.dumps(make_prep(fdt)))
    runtime_binary = tmp_path / "fake_amica"
    fake_code = r'''#!/usr/bin/env python3
import pathlib, sys
import numpy as np
param = pathlib.Path(sys.argv[1]).read_text().splitlines()
values = {}
for line in param:
    parts = line.split(maxsplit=1)
    if len(parts) == 2:
        values[parts[0]] = parts[1]
out = pathlib.Path(values["outdir"])
out.mkdir(parents=True, exist_ok=True)
n = int(values["pcakeep"])
d = int(values["data_dim"])
m = int(values["max_iter"])
for name, count in {
    "W":n*n, "A":n*n, "S":d*d, "mean":d, "c":n,
    "gm":1, "alpha":3*n, "mu":3*n, "sbeta":3*n, "rho":3*n,
}.items():
    np.ones(count, dtype="<f8").tofile(out/name)
np.arange(1,m+1,dtype="<f8").tofile(out/"LL")
print("min dll = 1.000000000000E-10")
print("min grad norm = 1.000000000000E-07")
print("minimum lrate = 1.000000000000E-08")
print("minimum data covariance eigenvalue = 1.000000000000E-09")
print("invsigmin = 1.000000000000E-08")
if values.get("load_A") == "1":
    for name in ("A","c","gm","alpha","mu","sbeta","rho"):
        print("reading " + name + " init from: checkpoint/" + name)
    print("reading mean from: checkpoint/mean")
    if values.get("load_sphere") == "0":
        print("getting the sphering matrix ...")
print("iter 1 lrate = 0.01 LL = 1.0 nd = 0.1")
'''
    runtime_binary.write_text(fake_code)
    runtime_binary.chmod(0o755)
    binary_sha = stage.sha256(runtime_binary)
    runtime_manifest = tmp_path / "runtime.json"
    runtime_manifest.write_text(json.dumps({
        "upstream_commit": stage.AMICA_COMMIT,
        "model_or_estimator_changed": False,
        "declared_settings_changed": False,
        "files": [{
            "path": runtime_binary.name,
            "bytes": runtime_binary.stat().st_size,
            "sha256": binary_sha,
        }],
    }))
    # Use a synthetic module-root to keep the test outputs outside the repo.
    first_dir = tmp_path / "stage-1"
    result1 = stage.run(Namespace(
        fdt=fdt, prep_json=prep, binary=runtime_binary,
        runtime_manifest=runtime_manifest, output_dir=first_dir,
        indir=None, threads=2, max_iter=8,
    ))
    assert result1["stage_index"] == 1
    assert result1["convergence_criteria_met"] is False
    second_dir = tmp_path / "stage-2"
    result2 = stage.run(Namespace(
        fdt=fdt, prep_json=prep, binary=runtime_binary,
        runtime_manifest=runtime_manifest, output_dir=second_dir,
        indir=first_dir, threads=2, max_iter=8,
    ))
    assert result2["stage_index"] == 2
    assert result2["warm_started_from_previous_stage"] is True
    assert result2["optimizer_state_restored"] is False
    assert result2["cumulative_stage_iteration_count"] == 16
    assert result2["warm_start_parameters_loaded"]["mean"] is True
    assert result2["warm_start_parameters_loaded"]["S_loaded"] is False
    assert result2["warm_start_parameters_loaded"]["S_recomputed_from_same_input"] is True
    assert result2["convergence_criteria_met"] is False
