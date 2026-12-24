#!/usr/bin/env python3
"""Run one full-recording AMICA stage with exact optimizer/RNG-state resume.

The estimator source is pinned upstream AMICA 1.7. The source patch adds only
checkpoint serialization/restoration plus guarded fixes to upstream parameter
loading. This runner recompiles the same patched source on every stage and
rejects a resume if the build fingerprint differs from the saved checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

from scripts.patch_amica_checkpoint_support import apply_patch
from scripts.run_amica_binary_stage import (
    AMICA_COMMIT,
    DATASET_COMMIT,
    THRESHOLDS,
    parse_log,
    validate_prepared_input,
)
from scripts.test_amica_checkpoint_equivalence import (
    apply_gfortran_test_seed_compat,
    compile_binary,
    parse_state,
)

MODEL_FILES = ("A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta", "rho", "LL", "comp_list")
CHECKPOINT_FILES = MODEL_FILES + ("checkpoint_state.txt", "checkpoint_rng_state.txt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command_output(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result.stdout.strip()


def build_patched_binary(upstream: Path, work: Path, compiler: str, threads: int) -> tuple[Path, dict[str, Any]]:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    patched = work / "patched-source"
    apply_patch(upstream, patched)
    # This is the deterministic GNU Fortran RNG compatibility path that was
    # used in the public continuous-vs-resumed bitwise equivalence test.
    apply_gfortran_test_seed_compat(patched)
    binary = work / "amica17-checkpoint"
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": str(threads),
        "OMP_DYNAMIC": "FALSE",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    compile_binary(patched, binary, compiler, env)
    source_hashes = {
        p.name: sha256(p)
        for p in sorted(upstream.glob("*.f90"))
        if p.is_file()
    }
    manifest = {
        "upstream_commit": AMICA_COMMIT,
        "source_sha256": source_hashes,
        "checkpoint_patch_sha256": sha256(Path(__file__).with_name("patch_amica_checkpoint_support.py")),
        "gnu_seed_compatibility": "full-length deterministic random_seed vector; seed family 20261224",
        "vector_math_backend": "GNU standard double-precision log/exp elementwise compatibility layer",
        "compiler": compiler,
        "compiler_version": command_output([compiler, "--version"]).splitlines()[0],
        "mpi_version": command_output(["mpirun", "--version"]).splitlines()[0],
        "compile_flags": ["-O2", "-fopenmp", "-cpp", "-ffree-line-length-none", "-fallow-argument-mismatch"],
        "link_flags": ["-fopenmp", "-lopenblas"],
        "omp_threads": threads,
        "openblas_threads": 1,
        "binary_sha256": sha256(binary),
    }
    return binary, manifest


def validate_checkpoint(checkpoint: Path, participant_id: str, prep: dict[str, Any],
                        build_manifest: dict[str, Any], max_total_iter: int) -> tuple[dict[str, str], int]:
    summary_path = checkpoint / "amica_stage_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Exact checkpoint lacks amica_stage_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    required_meta = {
        "participant_id": participant_id,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "amica_input_sha256": prep["amica_input_sha256"],
    }
    for key, expected in required_meta.items():
        if summary.get(key) != expected:
            raise ValueError(f"Exact checkpoint provenance mismatch: {key}")
    if not isinstance(summary.get("optimizer_state_restored"), bool):
        raise ValueError("Exact checkpoint lacks optimizer-state restoration provenance")
    if summary.get("fortran_rng_state_restored") is not summary.get("optimizer_state_restored"):
        raise ValueError("Exact checkpoint optimizer/RNG restoration provenance disagrees")
    expected_fingerprint = hashlib.sha256(json.dumps(build_manifest,sort_keys=True).encode()).hexdigest()
    if summary.get("build_fingerprint_sha256") != expected_fingerprint:
        raise ValueError("Exact checkpoint build fingerprint in summary does not match current build")
    if summary.get("convergence_criteria_met") is True:
        raise ValueError("Participant already met explicit AMICA convergence criteria; do not resume")
    old_build = json.loads((checkpoint / "amica_build_manifest.json").read_text(encoding="utf-8"))
    if old_build != build_manifest:
        raise ValueError("Exact checkpoint build fingerprint mismatch; refuse cross-build resume")
    missing = [name for name in CHECKPOINT_FILES if not (checkpoint / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Exact checkpoint files missing: {missing}")
    state = parse_state(checkpoint / "checkpoint_state.txt")
    completed = int(state["completed_iter"])
    if completed < 1 or completed >= max_total_iter:
        raise ValueError(f"Invalid exact checkpoint iteration {completed}")
    if int(summary["cumulative_stage_iteration_count"]) != completed:
        raise ValueError("Checkpoint iteration counter disagrees with stage summary")
    if (checkpoint / "LL").stat().st_size != max_total_iter * 8:
        raise ValueError("Checkpoint LL array does not retain the fixed global iteration length")
    hashes_path = checkpoint / "sha256_manifest.json"
    if not hashes_path.is_file():
        raise FileNotFoundError("Exact checkpoint lacks sha256_manifest.json")
    saved_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    for name in CHECKPOINT_FILES:
        if saved_hashes.get(name) != sha256(checkpoint / name):
            raise ValueError(f"Exact checkpoint hash mismatch: {name}")
    rng_lines = (checkpoint / "checkpoint_rng_state.txt").read_text(encoding="ascii").splitlines()
    if not rng_lines or int(rng_lines[0].strip()) < 1 or len(rng_lines) != int(rng_lines[0].strip()) + 1:
        raise ValueError("Malformed Fortran RNG checkpoint")
    rng_values = [int(x.strip()) for x in rng_lines[1:]]
    if any(x < 0 for x in rng_values):
        raise ValueError("Invalid negative Fortran RNG state entry")
    return state, completed


def build_parameters(fdt: Path, outdir: Path, participant_id: str, n_samples: int,
                     segment_end: int, max_total_iter: int, threads: int,
                     checkpoint: Path | None, state: dict[str, str] | None) -> str:
    fdt, outdir = fdt.resolve(), outdir.resolve()
    if any(ch.isspace() for ch in str(fdt) + str(outdir)):
        raise ValueError("AMICA input.param parser does not support spaces in data/output paths")
    if threads < 1 or threads > (os.cpu_count() or 1):
        raise ValueError("Invalid OpenMP thread count")
    if not 1 <= segment_end <= max_total_iter:
        raise ValueError("segment_end must be within max_total_iter")
    rows = [
        f"files {fdt}",
        f"outdir {outdir}{os.sep}",
        "block_size 128", "do_opt_block 0", "blk_min 16", "blk_step 16", "blk_max 128",
        "num_models 1", f"max_threads {threads}",
        "use_min_dll 1", "min_dll 0.000000000100",
        "use_grad_norm 1", "min_grad_norm 0.000000100000",
        "num_mix_comps 3", "pdftype 0",
        f"max_iter {max_total_iter}", "num_samples 1", "data_dim 63",
        f"field_dim {n_samples}", "field_blocksize 1",
        "do_history 0", "histstep 10",
        "lrate 0.010000", "minlrate 0.000000010000", "mineig 0.000000001000",
        "lratefact 0.500000", "rholrate 0.050000", "rho0 1.500000",
        "minrho 1.000000", "maxrho 2.000000", "rholratefact 0.500000",
        "do_newton 1", "newt_start 50", "newt_ramp 10", "newtrate 1.000000",
        "do_reject 0", "numrej 10", "rejsig 3.000000", "rejstart 1", "rejint 3",
        "writestep 100", "write_nd 0", "write_LLt 1",
        "decwindow 1", "max_decs 3", "fix_init 0",
        "update_A 1", "update_c 1", "update_gm 1", "update_alpha 1",
        "update_mu 1", "update_beta 1",
        "invsigmax 100.000000", "invsigmin 0.000000010000", "do_rho 1",
        "load_rej 0",
        f"load_A {1 if checkpoint else 0}",
        f"load_c {1 if checkpoint else 0}",
        f"load_gm {1 if checkpoint else 0}",
        f"load_alpha {1 if checkpoint else 0}",
        f"load_mu {1 if checkpoint else 0}",
        f"load_beta {1 if checkpoint else 0}",
        f"load_rho {1 if checkpoint else 0}",
        f"load_comp_list {1 if checkpoint else 0}",
        f"load_mean {1 if checkpoint else 0}",
        f"load_sphere {1 if checkpoint else 0}",
        "do_mean 1", "do_sphere 1", "doPCA 1",
        "pcakeep 62", "pcadb 30.000000",
        "byte_size 4", "doscaling 1", "scalestep 1",
        f"segment_end_iter {segment_end}",
    ]
    if checkpoint is not None:
        if state is None:
            raise ValueError("Resume requested without optimizer state")
        rows.extend([
            f"indir {checkpoint.resolve()}{os.sep}",
            f"resume_iter {state['completed_iter']}",
            f"resume_numeigs {state['numeigs']}",
            f"resume_sldet {state['sldet']}",
            f"resume_numrej {state['numrej']}",
            f"resume_numdecs {state['numdecs']}",
            f"resume_numincs {state['numincs']}",
            f"resume_numrestarts {state['numrestarts']}",
            f"resume_lrate {state['lrate']}",
            f"resume_lrate0 {state['lrate0']}",
            f"resume_rholrate {state['rholrate']}",
            f"resume_rholrate0 {state['rholrate0']}",
            f"resume_newtrate {state['newtrate']}",
        ])
    return "\n".join(rows) + "\n"


def run_stage(args: argparse.Namespace) -> dict[str, Any]:
    fdt = args.fdt.resolve()
    prep = json.loads(args.prep_json.read_text(encoding="utf-8"))
    input_info = validate_prepared_input(prep, fdt)
    if input_info["participant_id"] != args.participant_id:
        raise ValueError("CLI participant_id does not match preprocessing metadata")
    binary, build_manifest = build_patched_binary(
        args.upstream_source_dir.resolve(), args.build_dir.resolve(), args.compiler, args.threads
    )
    checkpoint = args.checkpoint_dir.resolve() if args.checkpoint_dir else None
    state: dict[str, str] | None = None
    previous_iter = 0
    if checkpoint is not None:
        state, previous_iter = validate_checkpoint(
            checkpoint, args.participant_id, prep, build_manifest, args.max_total_iter
        )
    segment_end = min(previous_iter + args.segment_iterations, args.max_total_iter)
    if segment_end <= previous_iter:
        raise ValueError("No iterations remain in the requested AMICA budget")
    outdir = args.output_dir.resolve()
    if outdir.exists():
        raise FileExistsError(f"Refusing to overwrite an existing stage output: {outdir}")
    outdir.mkdir(parents=True)
    param_path = outdir / "input.param"
    param_path.write_text(build_parameters(
        fdt, outdir, args.participant_id, input_info["n_samples"], segment_end,
        args.max_total_iter, args.threads, checkpoint, state,
    ), encoding="ascii")
    log_path = outdir / "amica_run.log"
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": str(args.threads),
        "OMP_DYNAMIC": "FALSE",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(
            ["mpirun", "--bind-to", "none", "-np", "1", str(binary), str(param_path)],
            cwd=outdir, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
        raise RuntimeError(f"Patched AMICA binary exited {proc.returncode}:\n{tail}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    converged, stop_reason, echoes, load_checks = parse_log(log_text)
    if checkpoint is not None:
        required = ("A", "c", "gm", "alpha", "mu", "sbeta", "rho", "mean", "comp_list")
        missing = [name for name in required if f"reading {name} " not in log_text and name != "comp_list"]
        if missing:
            raise RuntimeError(f"AMICA resume did not load expected checkpoint parameters: {missing}")
        for token in (
            "Restored LL prefix through iteration", "Restored AMICA RNG checkpoint",
            "resume_lrate =", "resume_rholrate =",
        ):
            if token not in log_text:
                raise RuntimeError(f"AMICA exact resume log lacks state restore marker: {token}")
        for key in ("A", "c", "gm", "alpha", "mu", "sbeta", "rho", "mean", "S_loaded"):
            if load_checks.get(key) is not True:
                raise RuntimeError(f"AMICA exact resume did not load checkpoint field {key}")
        if load_checks.get("S_recomputed_from_same_input") is True:
            raise RuntimeError("AMICA exact resume recomputed sphering instead of restoring checkpoint S")
    state_path = outdir / "checkpoint_state.txt"
    rng_path = outdir / "checkpoint_rng_state.txt"
    if not state_path.is_file() or not rng_path.is_file():
        raise FileNotFoundError("AMICA did not emit optimizer and RNG checkpoint files")
    new_state = parse_state(state_path)
    completed = int(new_state["completed_iter"])
    if completed <= previous_iter or completed > segment_end:
        raise ValueError(f"AMICA completed iteration {completed}; expected {previous_iter} < iter <= {segment_end}")
    ll_path = outdir / "LL"
    ll = np.fromfile(ll_path, dtype="<f8")
    if ll.size != args.max_total_iter:
        raise ValueError(f"LL record length {ll.size} != max_total_iter {args.max_total_iter}")
    if not np.isfinite(ll[:completed]).all() or np.any(ll[:completed] == 0.0):
        raise ValueError("LL prefix contains non-finite or zero values")
    w_bytes = (outdir / "W").stat().st_size
    n_components = math.isqrt(w_bytes // 8)
    if n_components < 1 or n_components*n_components*8 != w_bytes:
        raise ValueError("AMICA W output is not a square float64 matrix")
    expected_sizes = {
        "A": n_components*n_components*8, "W": n_components*n_components*8,
        "S": 63*63*8, "mean": 63*8, "c": n_components*8, "gm": 8,
        "alpha": 3*n_components*8, "mu": 3*n_components*8,
        "sbeta": 3*n_components*8, "rho": 3*n_components*8,
    }
    hashes = {}
    for name in CHECKPOINT_FILES:
        p = outdir / name
        if not p.is_file():
            raise FileNotFoundError(f"AMICA output missing checkpoint file {name}")
        if name in expected_sizes and p.stat().st_size != expected_sizes[name]:
            raise ValueError(f"AMICA output size mismatch for {name}")
        if name in expected_sizes and name not in ("comp_list",) and not np.isfinite(np.fromfile(p,dtype="<f8")).all():
            raise ValueError(f"AMICA output {name} contains non-finite values")
        hashes[name] = sha256(p)
    build_path = outdir / "amica_build_manifest.json"
    build_path.write_text(json.dumps(build_manifest, indent=2) + "\n", encoding="utf-8")
    hashes["input.param"] = sha256(param_path)
    hashes["amica_run.log"] = sha256(log_path)
    hashes["amica_build_manifest.json"] = sha256(build_path)
    summary = {
        "participant_id": args.participant_id,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "sampling_rate_hz": input_info["sampling_rate_hz"],
        "recording_duration_seconds": input_info["duration_seconds"],
        "n_samples": input_info["n_samples"],
        "n_channels": input_info["n_channels"],
        "amica_input_sha256": prep["amica_input_sha256"],
        "amica_input_units": "microV",
        "filter_hz": [1.0,45.0],
        "reference": "average EEG reference",
        "downsampled": False,
        "num_models": 1,
        "num_mix_comps": 3,
        "pcakeep": n_components,
        "n_components": n_components,
        "global_max_iter": args.max_total_iter,
        "segment_start_iter": previous_iter + 1,
        "segment_end_iter": completed,
        "stage_iterations_completed": completed - previous_iter,
        "cumulative_stage_iteration_count": completed,
        "optimizer_state_restored": checkpoint is not None,
        "optimizer_state_fields_restored": list(new_state.keys()) if checkpoint is not None else [],
        "fortran_rng_state_restored": checkpoint is not None,
        "build_fingerprint_sha256": hashlib.sha256(json.dumps(build_manifest,sort_keys=True).encode()).hexdigest(),
        "binary_sha256": build_manifest["binary_sha256"],
        "gnu_rng_seed_family": 20261224,
        "runtime_thresholds": echoes,
        "warm_started_from_previous_stage": False,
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
    (outdir / "amica_stage_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    (outdir / "sha256_manifest.json").write_text(json.dumps(hashes,indent=2)+"\n",encoding="utf-8")
    return summary


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fdt",required=True,type=Path)
    p.add_argument("--prep-json",required=True,type=Path)
    p.add_argument("--participant-id",required=True)
    p.add_argument("--upstream-source-dir",required=True,type=Path)
    p.add_argument("--build-dir",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--segment-iterations",type=int,default=100)
    p.add_argument("--max-total-iter",type=int,default=10000)
    p.add_argument("--compiler",default="mpifort")
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    result=run_stage(args)
    print(json.dumps(result,indent=2))
    print("EXACT_OPTIMIZER_STATE_RESUME="+str(result["optimizer_state_restored"]).lower())
    print("CONVERGENCE_CRITERIA_MET="+str(result["convergence_criteria_met"]).lower())
    print("STOP_REASON="+result["stop_reason"])
    print("CUMULATIVE_ITERATIONS="+str(result["cumulative_stage_iteration_count"]))
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}",file=sys.stderr)
        raise
