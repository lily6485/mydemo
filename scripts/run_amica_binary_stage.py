#!/usr/bin/env python3
"""Run one bounded iteration phase of the pinned AMICA full-recording fit.

A later phase may initialize from an earlier output directory using the
upstream Fortran loader (load_A/load_c/load_* plus load_mean/load_sphere).
This is a warm-started new AMICA invocation, NOT a bit-exact optimizer
checkpoint: iteration counters, learning-rate schedule and convergence
patience counters restart. The run record makes that distinction explicit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
AMICA_COMMIT = "2b364cd4a995c057a06409de55f0b8ada8a0f1d8"
N_CHANNELS, N_SAMPLES, SFREQ = 63, 8_446_880, 1000
DURATION = N_SAMPLES / SFREQ
FDT_BYTES = N_CHANNELS * N_SAMPLES * 4
INPUT_ORDER = (
    "Fortran column-major matrix layout (channels x samples); "
    "one 63-channel record per sample; streamed in 250000-sample blocks"
)
THRESHOLDS = {
    "min dll": 1e-10,
    "min grad norm": 1e-7,
    "minimum lrate": 1e-8,
    "minimum data covariance eigenvalue": 1e-9,
    "invsigmin": 1e-8,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_prepared_input(prep: dict[str, Any], fdt: Path) -> dict[str, Any]:
    participant_id = str(prep.get("participant_id", ""))
    if not re.fullmatch(r"sub-\d{3}", participant_id):
        raise ValueError("Invalid BIDS participant_id in preprocessing metadata")
    sampling_rate = float(prep.get("sampling_rate_hz", -1))
    n_samples = int(prep.get("n_samples", -1))
    n_channels = int(prep.get("n_channels", -1))
    duration = float(prep.get("recording_duration_seconds", -1))
    if n_channels != N_CHANNELS or sampling_rate != SFREQ or n_samples < 1:
        raise ValueError("Unsupported channel count or sampling rate for pinned AMICA cohort")
    if not math.isclose(duration, n_samples / sampling_rate, abs_tol=0.002):
        raise ValueError("Recording duration does not match samples and sampling rate")
    input_bytes = n_channels * n_samples * 4
    input_order = (
        "Fortran column-major matrix layout (channels x samples); "
        f"one {n_channels}-channel record per sample; streamed in 250000-sample blocks"
    )
    expected = {
        "dataset_git_commit": DATASET_COMMIT,
        "participant_id": participant_id,
        "sampling_rate_hz": sampling_rate,
        "n_samples": n_samples,
        "n_channels": n_channels,
        "amica_input_units": "microV",
        "reference": "average EEG reference",
        "reference_channel_count": N_CHANNELS,
        "downsampled": False,
        "mne_version": "1.13.2",
        "amica_input_order": input_order,
        "amica_input_bytes": input_bytes,
        "mne_to_amica_scale_factor": 1e6,
    }
    for key, value in expected.items():
        if prep.get(key) != value:
            raise ValueError(f"Preprocessing metadata mismatch: {key}")
    filt = prep.get("filter", {})
    if (
        (filt.get("l_freq_hz"), filt.get("h_freq_hz")) != (1.0, 45.0)
        or "MNE Raw.filter" not in filt.get("implementation", "")
    ):
        raise ValueError("Expected the frozen MNE Raw.filter 1-45 Hz preprocessing")
    if (
        not fdt.is_file()
        or fdt.stat().st_size != input_bytes
        or sha256(fdt) != prep.get("amica_input_sha256")
    ):
        raise ValueError("Prepared FDT byte count or SHA-256 mismatch")
    return {
        "participant_id": participant_id,
        "sampling_rate_hz": sampling_rate,
        "n_samples": n_samples,
        "n_channels": n_channels,
        "duration_seconds": duration,
        "input_bytes": input_bytes,
        "input_order": input_order,
    }


def expected_checkpoint_files(
    indir: Path, threads: int, n_channels: int = N_CHANNELS
) -> tuple[int, dict[str, int]]:
    required = {
        "A": None,
        "c": None,
        "gm": 8,
        "alpha": None,
        "mu": None,
        "sbeta": None,
        "rho": None,
        "mean": n_channels * 8,
        "S": n_channels * n_channels * 8,
    }
    missing = [name for name in required if not (indir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Warm-start checkpoint lacks files: {missing}")
    W = indir / "W"
    if not W.is_file():
        raise FileNotFoundError("Warm-start checkpoint lacks W")
    w_values = W.stat().st_size // 8
    n_components = math.isqrt(w_values)
    if n_components < 1 or n_components * n_components * 8 != W.stat().st_size:
        raise ValueError("Warm-start W is not a square float64 matrix")
    if n_components > 62:
        raise ValueError("Warm-start W dimension exceeds the frozen PCA rank 62")
    expected = {
        "A": n_components * n_components * 8,
        "c": n_components * 8,
        "gm": 8,
        "alpha": 3 * n_components * 8,
        "mu": 3 * n_components * 8,
        "sbeta": 3 * n_components * 8,
        "rho": 3 * n_components * 8,
        "mean": n_channels * 8,
        "S": n_channels * n_channels * 8,
    }
    for name, size in expected.items():
        path = indir / name
        if path.stat().st_size != size:
            raise ValueError(
                f"Checkpoint file {name} has {path.stat().st_size} bytes; expected {size}"
            )
        values = np.fromfile(path, dtype="<f8")
        if not np.isfinite(values).all():
            raise ValueError(f"Checkpoint file {name} contains non-finite values")
    ll = indir / "LL"
    if not ll.is_file() or ll.stat().st_size % 8:
        raise ValueError("Warm-start checkpoint lacks a valid LL array")
    summary_path = indir / "amica_stage_summary.json"
    if not summary_path.is_file():
        raise ValueError("Warm-start checkpoint lacks amica_stage_summary.json")
    previous = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        previous.get("dataset_git_commit") != DATASET_COMMIT
        or previous.get("upstream_amica_commit") != AMICA_COMMIT
        or previous.get("participant_id") is None
        or previous.get("full_recording") is not True
        or previous.get("convergence_criteria_met") is True
        or previous.get("amica_input_sha256") is None
    ):
        raise ValueError("Warm-start provenance is incompatible with this continuation")
    return n_components, expected


def build_input_param(
    fdt: Path,
    outdir: Path,
    threads: int,
    max_iter: int,
    indir: Path | None,
    n_components: int,
    n_samples: int = N_SAMPLES,
    n_channels: int = N_CHANNELS,
) -> str:
    fdt, outdir = fdt.resolve(), outdir.resolve()
    if any(ch.isspace() for ch in str(fdt) + str(outdir)):
        raise ValueError("Pinned AMICA input.param parser does not support spaces in paths")
    if indir is not None and any(ch.isspace() for ch in str(indir.resolve())):
        raise ValueError("Pinned AMICA input.param parser does not support spaces in indir")
    if threads < 1 or threads > (os.cpu_count() or 1):
        raise ValueError(f"threads must be 1..{os.cpu_count() or 1} visible CPUs")
    if max_iter < 1 or max_iter > 2500:
        raise ValueError("Each AMICA phase must use 1..2500 iterations")
    warm = indir is not None
    rows = [
        f"files {fdt}",
        f"outdir {outdir}{os.sep}",
        "block_size 128",
        "do_opt_block 0",
        "blk_min 16",
        "blk_step 16",
        "blk_max 128",
        "num_models 1",
        f"max_threads {threads}",
        "use_min_dll 1",
        "min_dll 0.000000000100",
        "use_grad_norm 1",
        "min_grad_norm 0.000000100000",
        "num_mix_comps 3",
        "pdftype 0",
        f"max_iter {max_iter}",
        "num_samples 1",
        f"data_dim {n_channels}",
        f"field_dim {n_samples}",
        "field_blocksize 1",
        "do_history 0",
        "histstep 10",
        "lrate 0.010000",
        "minlrate 0.000000010000",
        "mineig 0.000000001000",
        "lratefact 0.500000",
        "rholrate 0.050000",
        "rho0 1.500000",
        "minrho 1.000000",
        "maxrho 2.000000",
        "rholratefact 0.500000",
        "do_newton 1",
        "newt_start 50",
        "newt_ramp 10",
        "newtrate 1.000000",
        "do_reject 0",
        "numrej 10",
        "rejsig 3.000000",
        "rejstart 1",
        "rejint 3",
        "writestep 1000",
        "write_nd 0",
        "write_LLt 1",
        "decwindow 1",
        "max_decs 3",
        "fix_init 0",
        "update_A 1",
        "update_c 1",
        "update_gm 1",
        "update_alpha 1",
        "update_mu 1",
        "update_beta 1",
        "invsigmax 100.000000",
        "invsigmin 0.000000010000",
        "do_rho 1",
        "load_rej 0",
        # The pinned Fortran reader accepts load_A, not the wrapper's legacy
        # load_W spelling. A is the mixing matrix used to reconstruct W.
        f"load_A {1 if warm else 0}",
        f"load_c {1 if warm else 0}",
        f"load_gm {1 if warm else 0}",
        f"load_alpha {1 if warm else 0}",
        f"load_mu {1 if warm else 0}",
        f"load_beta {1 if warm else 0}",
        f"load_rho {1 if warm else 0}",
        "load_comp_list 0",
        f"load_mean {1 if warm else 0}",
        # The pinned upstream load_sphere branch fails to assign numeigs
        # before its determinant loop. Recompute the same deterministic
        # sphering matrix from this identical full-recording FDT instead.
        "load_sphere 0",
        "do_mean 1",
        "do_sphere 1",
        "doPCA 1",
        f"pcakeep {n_components}",
        "pcadb 30.000000",
        "byte_size 4",
        "doscaling 1",
        "scalestep 1",
    ]
    if warm:
        rows.append(f"indir {indir.resolve()}{os.sep}")
    return "\n".join(rows) + "\n"


def parse_log(log: str) -> tuple[bool, str, dict[str, float], dict[str, Any]]:
    observed: dict[str, float] = {}
    for label, expected in THRESHOLDS.items():
        match = re.search(
            rf"(?m)^\s*{re.escape(label)}\s*=\s*([0-9.Ee+-]+)",
            log,
        )
        if not match:
            raise ValueError(f"AMICA log lacks parameter echo: {label}")
        value = float(match.group(1))
        if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"AMICA parameter mismatch: {label}={value}")
        observed[label] = value
    load_checks: dict[str, Any] = {}
    for label, expected in (
        ("A", "reading A init from:"),
        ("c", "reading c init from:"),
        ("gm", "reading gm init from:"),
        ("alpha", "reading alpha init from:"),
        ("mu", "reading mu init from:"),
        ("sbeta", "reading sbeta init from:"),
        ("rho", "reading rho init from:"),
        ("mean", "reading mean from:"),
        ("S_loaded", "reading S from:"),
    ):
        load_checks[label] = expected in log
    load_checks["S_recomputed_from_same_input"] = "getting the sphering matrix" in log
    gradient = "Exiting because norm of weight gradient less than" in log
    likelihood = "Exiting because likelihood increasing by less than" in log
    if gradient:
        reason = "gradient_norm_threshold"
    elif likelihood:
        reason = "likelihood_increment_threshold"
    elif "Got NaN! Exiting" in log:
        reason = "nan_failure"
    elif "minimum change threshold met, exiting loop" in log:
        reason = "minimum_change_after_likelihood_decrease"
    else:
        reason = "max_iter_or_unknown_exit"
    return gradient or likelihood, reason, observed, load_checks


def run(args: argparse.Namespace) -> dict[str, Any]:
    fdt, binary, outdir = args.fdt.resolve(), args.binary.resolve(), args.output_dir.resolve()
    prep = json.loads(args.prep_json.read_text(encoding="utf-8"))
    input_info = validate_prepared_input(prep, fdt)
    n_samples = input_info["n_samples"]
    n_channels = input_info["n_channels"]
    repo_root = Path(__file__).resolve().parents[1]
    if outdir == repo_root or repo_root in outdir.parents or repo_root in fdt.parents:
        raise ValueError("Keep FDT and AMICA results outside the Git worktree")
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {outdir}")
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(f"Missing/non-executable AMICA binary: {binary}")
    manifest = json.loads(args.runtime_manifest.read_text(encoding="utf-8"))
    if (
        manifest.get("upstream_commit") != AMICA_COMMIT
        or manifest.get("model_or_estimator_changed") is not False
        or manifest.get("declared_settings_changed") is not False
    ):
        raise ValueError("AMICA runtime manifest violates the pinned source/estimator contract")
    binary_entry = next(
        (entry for entry in manifest.get("files", []) if entry.get("path") == binary.name),
        None,
    )
    if (
        binary_entry is None
        or binary.stat().st_size != binary_entry.get("bytes")
        or sha256(binary) != binary_entry.get("sha256")
    ):
        raise ValueError("AMICA binary size/SHA-256 does not match runtime manifest")

    indir = args.indir.resolve() if args.indir else None
    warm_start = indir is not None
    if warm_start:
        n_components, checkpoint_sizes = expected_checkpoint_files(
            indir, args.threads, n_channels=n_channels
        )
        previous_summary = json.loads(
            (indir / "amica_stage_summary.json").read_text(encoding="utf-8")
        )
        if previous_summary["amica_input_sha256"] != prep["amica_input_sha256"]:
            raise ValueError("Warm-start checkpoint was produced from a different FDT")
        if previous_summary.get("participant_id") != input_info["participant_id"]:
            raise ValueError("Warm-start checkpoint belongs to a different participant")
        if previous_summary.get("n_samples") != n_samples or previous_summary.get("n_channels") != n_channels:
            raise ValueError("Warm-start checkpoint dimensions differ from the current input")
        if previous_summary.get("convergence_criteria_met") is True:
            raise ValueError("Refusing to continue a checkpoint already marked converged")
        previous_stage = int(previous_summary.get("stage_index", 0))
        previous_iterations = int(previous_summary.get("cumulative_stage_iteration_count", 0))
        if previous_stage < 1 or previous_iterations < 1:
            raise ValueError("Warm-start checkpoint has invalid stage provenance")
    else:
        n_components, checkpoint_sizes = 62, {}
        previous_stage, previous_iterations = 0, 0

    if args.threads < 1 or args.threads > (os.cpu_count() or 1):
        raise ValueError(f"threads must be 1..{os.cpu_count() or 1} visible CPUs")
    outdir.mkdir(parents=True, exist_ok=True)
    param = outdir / "input.param"
    param.write_text(
        build_input_param(
            fdt, outdir, args.threads, args.max_iter, indir, n_components,
            n_samples=n_samples, n_channels=n_channels,
        ),
        encoding="ascii",
    )

    log_path = outdir / "amica_run.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_DYNAMIC"] = "FALSE"
    env["MKL_NUM_THREADS"] = "1"
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(
            [str(binary), str(param)],
            cwd=outdir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if proc.returncode:
        raise RuntimeError(f"AMICA binary exited {proc.returncode}; inspect {log_path}")

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    converged, stop_reason, echoes, load_checks = parse_log(log_text)
    if warm_start:
        required_loaded = {
            name: loaded for name, loaded in load_checks.items()
            if name not in {"S_loaded"}
        }
        missing = [name for name, loaded in required_loaded.items() if not loaded]
        if missing:
            raise RuntimeError(
                "AMICA did not load all model parameters or recompute sphering: "
                f"{missing}"
            )
        if load_checks["S_loaded"]:
            raise RuntimeError(
                "Unexpected load_sphere path activated; the pinned upstream branch "
                "is known to leave numeigs uninitialized."
            )
    ll_path = outdir / "LL"
    if not ll_path.is_file():
        raise FileNotFoundError("AMICA did not produce LL")
    ll = np.fromfile(ll_path, dtype="<f8")
    good = np.flatnonzero(np.isfinite(ll) & (ll != 0.0))
    if not good.size:
        raise ValueError("AMICA LL has no nonzero finite iterations")
    iterations = int(good[-1] + 1)
    if iterations > args.max_iter or np.any(~np.isfinite(ll[:iterations])):
        raise ValueError("AMICA LL prefix is malformed or exceeds this phase cap")
    if np.any(ll[:iterations] == 0.0):
        raise ValueError("AMICA LL prefix contains a zero before its last nonzero value")

    n_components = int(round(np.sqrt((outdir / "W").stat().st_size / 8)))
    expected_outputs = {
        "W": n_components * n_components * 8,
        "A": n_components * n_components * 8,
        "S": n_channels * n_channels * 8,
        "mean": n_channels * 8,
        "c": n_components * 8,
        "gm": 8,
        "alpha": 3 * n_components * 8,
        "mu": 3 * n_components * 8,
        "sbeta": 3 * n_components * 8,
        "rho": 3 * n_components * 8,
    }
    hashes = {
        "input.param": sha256(param),
        "amica_run.log": sha256(log_path),
        "LL": sha256(ll_path),
    }
    for name, size in expected_outputs.items():
        path = outdir / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or malformed AMICA output {name}")
        if not np.isfinite(np.fromfile(path, dtype="<f8")).all():
            raise ValueError(f"Non-finite AMICA output {name}")
        hashes[name] = sha256(path)

    stage_index = previous_stage + 1
    cumulative_iterations = previous_iterations + iterations
    summary = {
        "participant_id": input_info["participant_id"],
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "sampling_rate_hz": input_info["sampling_rate_hz"],
        "recording_duration_seconds": input_info["duration_seconds"],
        "n_samples": n_samples,
        "n_channels": n_channels,
        "amica_input_units": "microV",
        "amica_input_order": input_info["input_order"],
        "amica_input_sha256": prep["amica_input_sha256"],
        "filter_hz": [1.0, 45.0],
        "reference": "average EEG reference",
        "downsampled": False,
        "mne_version": "1.13.2",
        "num_models": 1,
        "num_mix_comps": 3,
        "pcakeep": n_components,
        "max_iter_per_stage": args.max_iter,
        "threads": args.threads,
        "runtime_thresholds": echoes,
        "stage_index": stage_index,
        "stage_iterations_completed": iterations,
        "cumulative_stage_iteration_count": cumulative_iterations,
        "warm_started_from_previous_stage": warm_start,
        "optimizer_state_restored": False,
        "warm_start_parameters_loaded": load_checks,
        "warm_start_source_stage": previous_stage if warm_start else None,
        "warm_start_source_checkpoint_sha256": {
            name: sha256(indir / name) for name in checkpoint_sizes
        } if warm_start else {},
        "stop_reason": stop_reason,
        "convergence_criteria_met": converged,
        "fit_usable_for_component_review": False,
        "component_adjudication_complete": False,
        "residual_epoch_review_complete": False,
        "technical_gate_a_complete": False,
        "confirmatory_model_ready": False,
        "not_applied_to_connectivity": True,
        "raw_eeg_included_in_output": False,
        "prepared_fdt_included_in_output": False,
        "output_sha256": hashes,
    }
    (outdir / "amica_stage_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    (outdir / "sha256_manifest.json").write_text(
        json.dumps(hashes, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fdt", required=True, type=Path)
    parser.add_argument("--prep-json", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--runtime-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--indir", type=Path)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-iter", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
