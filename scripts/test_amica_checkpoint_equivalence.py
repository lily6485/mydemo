#!/usr/bin/env python3
"""Compile pinned AMICA and prove checkpoint/resume equals one continuous fit.

This is a software-equivalence test on synthetic data only. It never uses EEG
from ds003838 and is not an empirical or scientific AMICA result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_amica_optimizer_checkpoint_stage import patch_initial_random_seed

from patch_amica_checkpoint_support import apply_patch

FLOAT_FILES = ("A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta", "rho", "LL")
INTEGER_FILES = ("comp_list",)


def run_command(command: list[str], cwd: Path, env: dict[str, str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
            check=False, text=True,
        )
    if completed.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-8000:]
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n"
            f"Log tail:\n{tail}"
        )


def apply_gfortran_test_seed_compat(source_dir: Path) -> None:
    """Replace the nonportable two-integer RNG seed with a deterministic full seed.

    GNU Fortran 15 requires the random_seed PUT vector to have the size reported
    by random_seed(size=...). The test shim preserves deterministic, nontrivial
    random initialization in BOTH the continuous and checkpointed binaries.
    This is test-only portability code; the production run must record and use
    its own explicitly specified full-length seed vector.
    """
    source = source_dir / "amica17.f90"
    text = source.read_text(encoding="utf-8")
    old_call = "call random_seed(PUT = c1 * (myrank+1) * (seed+myrank+1))"
    new_call = """block
integer :: gnu_seed_size, gnu_seed_i
integer, allocatable :: gnu_seed(:)
call random_seed(size=gnu_seed_size)
allocate(gnu_seed(gnu_seed_size))
do gnu_seed_i = 1,gnu_seed_size
   gnu_seed(gnu_seed_i) = modulo(20261224 + 37*(myrank+1) + 104729*gnu_seed_i, 2147483646) + 1
end do
call random_seed(put=gnu_seed)
deallocate(gnu_seed)
end block"""
    if text.count(old_call) != 1:
        raise ValueError(
            "Pinned source does not contain exactly one upstream random_seed call; "
            "refuse to apply the GFortran test-only compatibility shim."
        )
    source.write_text(text.replace(old_call, new_call, 1), encoding="utf-8")


def write_gnu_vector_math_compat(source_dir: Path) -> None:
    """Provide exact elementwise standard log/exp calls for GNU builds.

    The pinned non-MKL path calls vrda_log/vrda_exp but the repository does not
    include those external objects. These loops implement the same elementwise
    mathematical functions with the compiler's standard double-precision
    intrinsics; they are not approximations or no-op stubs.
    """
    source = """subroutine vrda_log(n, x, y)
implicit none
integer, intent(in) :: n
double precision, intent(in) :: x(n)
double precision, intent(out) :: y(n)
integer :: i
do i = 1,n
   y(i) = log(x(i))
end do
end subroutine vrda_log

subroutine vrda_exp(n, x, y)
implicit none
integer, intent(in) :: n
double precision, intent(in) :: x(n)
double precision, intent(out) :: y(n)
integer :: i
do i = 1,n
   y(i) = exp(x(i))
end do
end subroutine vrda_exp
"""
    (source_dir / "vrda_gnu_compat.f90").write_text(source, encoding="utf-8")


def compile_binary(source_dir: Path, binary: Path, compiler: str, env: dict[str, str]) -> None:
    flags = [
        "-O2", "-fopenmp", "-cpp", "-ffree-line-length-none",
        "-fallow-argument-mismatch",
    ]
    write_gnu_vector_math_compat(source_dir)
    run_command(
        [compiler, *flags, "-c", "funmod2.f90", "-o", "funmod2.o"],
        source_dir, env, source_dir / "compile-funmod2.log",
    )
    run_command(
        [compiler, *flags, "-c", "amica17.f90", "-o", "amica17.o"],
        source_dir, env, source_dir / "compile-amica17.log",
    )
    run_command(
        [compiler, *flags, "-c", "vrda_gnu_compat.f90", "-o", "vrda_gnu_compat.o"],
        source_dir, env, source_dir / "compile-vrda-compat.log",
    )
    run_command(
        [compiler, "-fopenmp", "amica17.o", "funmod2.o", "vrda_gnu_compat.o",
         "-lopenblas", "-o", str(binary)],
        source_dir, env, source_dir / "link-amica17.log",
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_synthetic_fdt(path: Path, rng_seed: int, n_samples: int = 4096) -> dict[str, Any]:
    rng = np.random.default_rng(rng_seed)
    n_channels = 63
    # Rank-62 average-referenced matrix. This is generated test data only.
    data = rng.standard_normal((n_channels, n_samples), dtype=np.float64)
    data -= data.mean(axis=0, keepdims=True)
    payload = np.asarray(data, dtype="<f4", order="F").ravel(order="F")
    payload.tofile(path)
    return {
        "n_channels": n_channels,
        "n_samples": n_samples,
        "input_bytes": path.stat().st_size,
        "input_sha256": sha256(path),
        "data_origin": "synthetic Gaussian test matrix; not EEG",
        "serialization": "little-endian float32; Fortran column-major channels x samples",
    }


def base_parameters(fdt: Path, outdir: Path, threads: int, *, resume: bool = False) -> dict[str, str]:
    # The estimator and core wrapper settings are shared by all three runs.
    values = {
        "files": str(fdt.resolve()),
        "outdir": str(outdir.resolve()) + os.sep,
        "block_size": "128",
        "do_opt_block": "0",
        "blk_min": "16",
        "blk_step": "16",
        "blk_max": "128",
        "num_models": "1",
        "max_threads": str(threads),
        "use_min_dll": "0",       # test-only: force fixed iteration count
        "min_dll": "0.0000000001",
        "use_grad_norm": "0",     # test-only: force fixed iteration count
        "min_grad_norm": "-1.0",        # test-only: disable early exit on tiny gradient
        "num_mix_comps": "3",
        "pdftype": "0",
        "max_iter": "100",        # total global iteration count across segments
        "num_samples": "1",
        "data_dim": "63",
        "field_dim": "4096",
        "do_history": "0",
        "histstep": "10",
        "lrate": "0.01",
        "minlrate": "1.000E-30",  # avoid early stop in this fixed-iteration software test
        "lratefact": "0.5",
        "rholrate": "0.05",
        "rho0": "1.5",
        "minrho": "1.0",
        "maxrho": "2.0",
        "rholratefact": "0.5",
        "do_newton": "1",
        "newt_start": "50",        # crosses the checkpoint boundary at iteration 40
        "newt_ramp": "10",
        "newtrate": "1.0",
        "do_reject": "0",
        "numrej": "10",
        "rejsig": "3.0",
        "rejstart": "1",
        "rejint": "3",
        "writestep": "1000",
        "write_nd": "0",
        "write_LLt": "1",
        "decwindow": "1",
        "max_decs": "3",
        "fix_init": "0",           # test deterministic seeded nontrivial initialization
        "update_A": "1",
        "update_c": "1",
        "update_gm": "1",
        "update_alpha": "1",
        "update_mu": "1",
        "update_beta": "1",
        "invsigmax": "100.0",
        "invsigmin": "0.00000001",
        "do_rho": "1",
        "load_rej": "0",
        "load_A": "0",
        "load_W": "0",
        "load_c": "0",
        "load_gm": "0",
        "load_alpha": "0",
        "load_mu": "0",
        "load_beta": "0",
        "load_rho": "0",
        "load_comp_list": "0",
        "load_mean": "0",
        "load_sphere": "0",
        "do_mean": "1",
        "do_sphere": "1",
        "doPCA": "1",
        "pcakeep": "62",
        "pcadb": "30.0",
        "byte_size": "4",
        "doscaling": "1",
        "scalestep": "1",
    }
    return values


def write_param(path: Path, values: dict[str, str]) -> None:
    path.write_text("".join(f"{key} {value}\n" for key, value in values.items()), encoding="ascii")


def launch(binary: Path, param: Path, cwd: Path, env: dict[str, str], log: Path) -> None:
    run_command(["mpirun", "--bind-to", "none", "-np", "1", str(binary), str(param)],
                cwd, env, log)


def parse_state(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        bits = line.split()
        if len(bits) != 2:
            raise ValueError(f"Malformed checkpoint state line: {line!r}")
        result[bits[0]] = bits[1]
    expected = {
        "completed_iter", "numeigs", "sldet", "numrej", "numdecs", "numincs", "numrestarts",
        "lrate", "lrate0", "rholrate", "rholrate0", "newtrate",
    }
    if set(result) != expected:
        raise ValueError(f"Checkpoint state fields mismatch: {set(result) ^ expected}")
    return result


def compare_outputs(
    reference: Path, resumed: Path, names: tuple[str, ...] | None = None
) -> dict[str, Any]:
    """Compare selected saved model files and return all differences without early exit."""
    comparisons: dict[str, Any] = {}
    for name in names or (FLOAT_FILES + INTEGER_FILES):
        a, b = reference / name, resumed / name
        if not a.is_file() or not b.is_file():
            raise FileNotFoundError(f"Missing AMICA output for equivalence comparison: {name}")
        left, right = a.read_bytes(), b.read_bytes()
        if len(left) != len(right):
            comparisons[name] = {
                "byte_identical": False,
                "reference_bytes": len(left),
                "resumed_bytes": len(right),
                "max_abs_difference": None,
                "max_relative_to_reference": None,
                "sha256_reference": sha256(a),
                "sha256_resumed": sha256(b),
            }
            continue
        exact = left == right
        maximum = None
        relative = None
        all_finite = None
        first_nonfinite_reference = None
        first_nonfinite_resumed = None
        if name in FLOAT_FILES:
            # Always inspect floating-point payloads, including byte-identical
            # files, so exact equality still records finiteness and a numeric
            # absolute difference of zero rather than leaving null metrics.
            x = np.fromfile(a, dtype="<f8")
            y = np.fromfile(b, dtype="<f8")
            if x.shape == y.shape:
                finite_x = np.isfinite(x)
                finite_y = np.isfinite(y)
                all_finite = bool(finite_x.all() and finite_y.all())
                if not finite_x.all():
                    first_nonfinite_reference = int(np.flatnonzero(~finite_x)[0])
                if not finite_y.all():
                    first_nonfinite_resumed = int(np.flatnonzero(~finite_y)[0])
                if all_finite:
                    maximum = float(np.max(np.abs(x - y))) if x.size else 0.0
                    relative = float(maximum / max(float(np.max(np.abs(x))), 1e-300))
        comparisons[name] = {
            "byte_identical": exact,
            "all_finite": all_finite,
            "first_nonfinite_reference_index": first_nonfinite_reference,
            "first_nonfinite_resumed_index": first_nonfinite_resumed,
            "max_abs_difference": maximum,
            "max_relative_to_reference": relative,
            "sha256_reference": sha256(a),
            "sha256_resumed": sha256(b),
        }
    return comparisons


def compare_ll_prefix(reference: Path, checkpoint: Path, n_iter: int) -> dict[str, Any]:
    left_path, right_path = reference / "LL", checkpoint / "LL"
    if not left_path.is_file() or not right_path.is_file():
        raise FileNotFoundError("Missing LL file in baseline-40/checkpoint comparison")
    left = np.fromfile(left_path, dtype="<f8")
    right = np.fromfile(right_path, dtype="<f8")
    right_prefix = right[:n_iter]
    if left.shape != (n_iter,) or right_prefix.shape != (n_iter,):
        return {
            "byte_identical": False,
            "reference_shape": list(left.shape),
            "checkpoint_shape": list(right.shape),
            "prefix_shape": list(right_prefix.shape),
        }
    exact = left.tobytes() == right_prefix.tobytes()
    finite = bool(np.isfinite(left).all() and np.isfinite(right_prefix).all())
    max_abs = (
        float(np.max(np.abs(left - right_prefix)))
        if left.size and finite else None
    )
    return {
        "byte_identical": exact,
        "max_abs_difference": max_abs,
        "sha256_reference_prefix": hashlib.sha256(left.tobytes()).hexdigest(),
        "sha256_checkpoint_prefix": hashlib.sha256(right_prefix.tobytes()).hexdigest(),
        "finite": finite,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    upstream = args.upstream_source_dir.resolve()
    work = args.work_dir.resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    baseline_src = work / "baseline-src"
    shutil.copytree(upstream, baseline_src)
    patched_src = work / "patched-src"
    apply_patch(upstream, patched_src)

    # Apply the production deterministic full-length Fortran seed patch to
    # both builds. A fixed synthetic-test seed makes the uninterrupted baseline
    # and checkpointed binary directly comparable; participant jobs derive
    # their own stable seed from participant ID and the pinned dataset commit.
    production_test_seed = 20261224
    patch_initial_random_seed(baseline_src, production_test_seed)
    patch_initial_random_seed(patched_src, production_test_seed)

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": str(args.threads),
        "OMP_DYNAMIC": "FALSE",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    baseline_binary = work / "amica17-baseline"
    patched_binary = work / "amica17-checkpoint"
    compile_binary(baseline_src, baseline_binary, args.compiler, env)
    compile_binary(patched_src, patched_binary, args.compiler, env)

    fdt = work / "synthetic_test_input.fdt"
    input_manifest = write_synthetic_fdt(fdt, args.seed)
    baseline_out = work / "baseline-continuous"
    baseline40_out = work / "baseline-40"
    baseline41_out = work / "baseline-41"
    first_out = work / "checkpoint-segment-1"
    resumed41_out = work / "checkpoint-resumed-41"
    resumed_out = work / "checkpoint-resumed"
    for folder in (baseline_out, baseline40_out, baseline41_out, first_out, resumed41_out, resumed_out):
        folder.mkdir(parents=True)

    # Reference: one uninterrupted 100-iteration fit with the unmodified source.
    baseline_params = base_parameters(fdt, baseline_out, args.threads)
    baseline_params["max_iter"] = "100"
    write_param(baseline_out / "input.param", baseline_params)
    launch(baseline_binary, baseline_out / "input.param", baseline_out, env,
           baseline_out / "run.log")

    # Independent reference snapshot at exactly 40 iterations. This separates
    # a first-segment/patch side effect from an optimizer-state resume problem.
    baseline40_params = base_parameters(fdt, baseline40_out, args.threads)
    baseline40_params["max_iter"] = "40"
    write_param(baseline40_out / "input.param", baseline40_params)
    launch(baseline_binary, baseline40_out / "input.param", baseline40_out, env,
           baseline40_out / "run.log")

    baseline41_params = base_parameters(fdt, baseline41_out, args.threads)
    baseline41_params["max_iter"] = "41"
    write_param(baseline41_out / "input.param", baseline41_params)
    launch(baseline_binary, baseline41_out / "input.param", baseline41_out, env,
           baseline41_out / "run.log")

    # Patched binary: stop after iteration 40, leaving the full 100-iteration
    # LL record with the completed prefix and all model/optimizer/RNG state.
    first_params = base_parameters(fdt, first_out, args.threads)
    first_params["segment_end_iter"] = "40"
    write_param(first_out / "input.param", first_params)
    launch(patched_binary, first_out / "input.param", first_out, env,
           first_out / "run.log")
    state_path = first_out / "checkpoint_state.txt"
    rng_path = first_out / "checkpoint_rng_state.txt"
    if not state_path.is_file() or not rng_path.is_file():
        raise FileNotFoundError("Patched AMICA did not write both state and RNG checkpoints")
    state = parse_state(state_path)
    if int(state["completed_iter"]) != 40:
        log_path = first_out / "run.log"
        log_tail = (
            log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            if log_path.is_file() else "<no AMICA run log>"
        )
        raise AssertionError(
            f"Expected checkpoint at iteration 40; state={state}. "
            f"AMICA first-segment log tail:\\n{log_tail}"
        )

    if int(state["numeigs"]) != 62:
        raise AssertionError(f"Expected 62 retained dimensions in synthetic checkpoint; got {state['numeigs']}")

    # Re-run exactly one update after the checkpoint, then compare it to
    # the uninterrupted baseline at iteration 41. This localizes resume-only
    # divergence before the Newton schedule begins at iteration 50.
    resume41_params = base_parameters(fdt, resumed41_out, args.threads)
    resume41_params.update({
        "indir": str(first_out.resolve()) + os.sep,
        "resume_iter": state["completed_iter"],
        "segment_end_iter": "41",
        "resume_numeigs": state["numeigs"],
        "resume_sldet": state["sldet"],
        "resume_numrej": state["numrej"],
        "resume_numdecs": state["numdecs"],
        "resume_numincs": state["numincs"],
        "resume_numrestarts": state["numrestarts"],
        "resume_lrate": state["lrate"],
        "resume_lrate0": state["lrate0"],
        "resume_rholrate": state["rholrate"],
        "resume_rholrate0": state["rholrate0"],
        "resume_newtrate": state["newtrate"],
        "load_A": "1",
        "load_c": "1",
        "load_gm": "1",
        "load_alpha": "1",
        "load_mu": "1",
        "load_beta": "1",
        "load_rho": "1",
        "load_comp_list": "1",
        "load_mean": "1",
        "load_sphere": "1",
    })
    write_param(resumed41_out / "input.param", resume41_params)
    launch(patched_binary, resumed41_out / "input.param", resumed41_out, env,
           resumed41_out / "run.log")

    # Full 40+60 run.
    resume_params = base_parameters(fdt, resumed_out, args.threads)
    resume_params.update({
        "indir": str(first_out.resolve()) + os.sep,
        "resume_iter": state["completed_iter"],
        "segment_end_iter": "100",
        "resume_numeigs": state["numeigs"],
        "resume_sldet": state["sldet"],
        "resume_numrej": state["numrej"],
        "resume_numdecs": state["numdecs"],
        "resume_numincs": state["numincs"],
        "resume_numrestarts": state["numrestarts"],
        "resume_lrate": state["lrate"],
        "resume_lrate0": state["lrate0"],
        "resume_rholrate": state["rholrate"],
        "resume_rholrate0": state["rholrate0"],
        "resume_newtrate": state["newtrate"],
        "load_A": "1",
        "load_c": "1",
        "load_gm": "1",
        "load_alpha": "1",
        "load_mu": "1",
        "load_beta": "1",
        "load_rho": "1",
        "load_comp_list": "1",
        "load_mean": "1",
        "load_sphere": "1",
    })
    write_param(resumed_out / "input.param", resume_params)
    launch(patched_binary, resumed_out / "input.param", resumed_out, env,
           resumed_out / "run.log")
    comparisons = compare_outputs(baseline_out, resumed_out)
    model_files = tuple(name for name in FLOAT_FILES + INTEGER_FILES if name != "LL")
    model_outputs_byte_identical = all(comparisons[name]["byte_identical"] for name in model_files)
    ll_comparison = comparisons["LL"]
    ll_numerically_within_tolerance = (
        ll_comparison.get("all_finite") is True
        and ll_comparison.get("max_abs_difference") is not None
        and ll_comparison["max_abs_difference"] <= 1e-10
    )

    first_segment_comparisons = compare_outputs(
        baseline40_out, first_out,
        names=tuple(name for name in FLOAT_FILES + INTEGER_FILES if name != "LL"),
    )
    first_segment_model_identical = all(
        item["byte_identical"] for item in first_segment_comparisons.values()
    )
    first_segment_ll = compare_ll_prefix(baseline40_out, first_out, 40)
    resumed41_comparisons = compare_outputs(
        baseline41_out, resumed41_out,
        names=tuple(name for name in FLOAT_FILES + INTEGER_FILES if name != "LL"),
    )
    resumed41_identical = all(
        item["byte_identical"] for item in resumed41_comparisons.values()
    )
    resumed41_ll_prefix = compare_ll_prefix(baseline41_out, resumed41_out, 41)

    # Collect only diagnostic log lines relevant to restored values and the
    # first resumed update; no user data are contained in this synthetic run.
    def relevant_log(path: Path) -> list[str]:
        if not path.is_file():
            return []
        needles = (
            "resume_", "iter", "Likelihood decreasing", "Starting Newton",
            "Hessian", "minimum change", "Restored LL", "numeigs =",
        )
        return [
            line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if any(needle.lower() in line.lower() for needle in needles)
        ][-100:]

    diagnostic_logs = {
        "first_segment": relevant_log(first_out / "run.log"),
        "resume41": relevant_log(resumed41_out / "run.log"),
        "resume100": relevant_log(resumed_out / "run.log"),
    }

    resume41_model_identical = all(
        item["byte_identical"] for item in resumed41_comparisons.values()
    )
    resume41_ll_ok = (
        resumed41_ll_prefix.get("finite") is True
        and resumed41_ll_prefix.get("max_abs_difference") is not None
        and resumed41_ll_prefix["max_abs_difference"] <= 1e-10
    )
    equivalent = (
        model_outputs_byte_identical and ll_numerically_within_tolerance
        and resume41_model_identical and resume41_ll_ok
    )

    return {
        "status": (
            "synthetic_checkpoint_resume_numerically_equivalent"
            if equivalent else
            "synthetic_checkpoint_resume_not_equivalent"
        ),
        "all_model_outputs_byte_identical": model_outputs_byte_identical,
        "ll_numerically_within_tolerance": ll_numerically_within_tolerance,
        "ll_max_abs_difference": ll_comparison.get("max_abs_difference"),
        "ll_absolute_tolerance": 1e-10,
        "resumed_iteration_41_model_outputs_byte_identical": resume41_model_identical,
        "resumed_iteration_41_LL_within_tolerance": resume41_ll_ok,
        "first_segment_model_outputs_byte_identical": first_segment_model_identical,
        "first_segment_LL_prefix": first_segment_ll,
        "first_segment_model_comparisons": first_segment_comparisons,
        "resumed_iteration_41_model_outputs_byte_identical": resumed41_identical,
        "resumed_iteration_41_model_comparisons": resumed41_comparisons,
        "resumed_iteration_41_LL_prefix": resumed41_ll_prefix,
        "diagnostic_logs": diagnostic_logs,
        "pinned_upstream_commit": "2b364cd4a995c057a06409de55f0b8ada8a0f1d8",
        "compiler": args.compiler,
        "vector_math_backend": "GNU standard double-precision log/exp elementwise compatibility layer; no approximation",
        "threads": args.threads,
        "reference_iterations": 100,
        "first_segment_iterations": 40,
        "resumed_iterations": 60,
        "synthetic_input": input_manifest,
        "checkpoint_state": state,
        "compared_model_outputs": comparisons,
        "scientific_eeg_result": False,
        "used_ds003838_data": False,
        "raw_eeg_fetched": False,
        "confirmatory_model_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--compiler", default="mpifort")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    result = run(args)
    output = args.work_dir / "checkpoint_equivalence_result.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] != "synthetic_checkpoint_resume_numerically_equivalent":
        raise SystemExit("Checkpoint/resume numerical equivalence failed; see per-file diagnostics above.")


if __name__ == "__main__":
    main()
