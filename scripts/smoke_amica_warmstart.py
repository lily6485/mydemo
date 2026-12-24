#!/usr/bin/env python3
"""Exercise the pinned AMICA binary's native parameter warm-start loader.

Synthetic-only engineering smoke. It does not read or write participant EEG.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from scripts.run_amica_binary_stage import build_input_param, THRESHOLDS

AMICA_COMMIT = "2b364cd4a995c057a06409de55f0b8ada8a0f1d8"
LOAD_MESSAGES = (
    "reading A init from:",
    "reading c init from:",
    "reading gm init from:",
    "reading alpha init from:",
    "reading mu init from:",
    "reading sbeta init from:",
    "reading rho init from:",
    "reading mean from:",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_log(log_path: Path, require_loads: bool) -> dict[str, float]:
    log = log_path.read_text(encoding="utf-8", errors="replace")
    observed = {}
    for label, expected in THRESHOLDS.items():
        match = re.search(
            rf"(?m)^\s*{re.escape(label)}\s*=\s*([0-9.Ee+-]+)",
            log,
        )
        if match is None:
            raise RuntimeError(f"AMICA log lacks parameter echo: {label}")
        actual = float(match.group(1))
        if not np.isclose(actual, expected, rtol=1e-9, atol=0.0):
            raise RuntimeError(f"AMICA threshold mismatch: {label}={actual}")
        observed[label] = actual
    if require_loads:
        missing = [message for message in LOAD_MESSAGES if message not in log]
        if missing:
            raise RuntimeError(f"Warm-start failed to load all model parameters: {missing}")
        if "getting the sphering matrix" not in log:
            raise RuntimeError("Warm-start did not recompute the deterministic sphering matrix")
        if "reading S from:" in log:
            raise RuntimeError("Unexpected unsafe load_sphere branch was activated")
    return observed


def verify_outputs(output: Path, data_dim: int = 63) -> tuple[int, dict[str, str]]:
    expected_files = (
        "W", "A", "S", "mean", "c", "gm",
        "alpha", "mu", "sbeta", "rho", "LL",
    )
    for name in expected_files:
        path = output / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing AMICA output {name}")
        values = np.fromfile(path, dtype="<f8")
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"AMICA output {name} is empty or non-finite")
    w = np.fromfile(output / "W", dtype="<f8")
    n_components = int(round(np.sqrt(w.size)))
    if n_components * n_components != w.size or not (1 <= n_components <= 62):
        raise ValueError("AMICA W is not a square matrix within the requested PCA rank")
    expected = {
        "W": n_components * n_components * 8,
        "A": n_components * n_components * 8,
        "S": data_dim * data_dim * 8,
        "mean": data_dim * 8,
        "c": n_components * 8,
        "gm": 8,
        "alpha": 3 * n_components * 8,
        "mu": 3 * n_components * 8,
        "sbeta": 3 * n_components * 8,
        "rho": 3 * n_components * 8,
    }
    hashes = {}
    for name, size in expected.items():
        path = output / name
        if path.stat().st_size != size:
            raise ValueError(f"AMICA {name} size mismatch")
        hashes[name] = sha256(path)
    return n_components, hashes


def invoke(binary: Path, fdt: Path, outdir: Path, threads: int,
           max_iter: int, indir: Path | None) -> dict:
    outdir.mkdir(parents=True, exist_ok=False)
    param = outdir / "input.param"
    param.write_text(
        build_input_param(
            fdt=fdt,
            outdir=outdir,
            threads=threads,
            max_iter=max_iter,
            indir=indir,
            n_components=62 if indir is None else infer_components(indir),
            n_samples=25_000,
        ),
        encoding="ascii",
    )
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": str(threads),
        "OMP_DYNAMIC": "FALSE",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    log_path = outdir / "amica_run.log"
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(
            [str(binary), str(param)],
            cwd=outdir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=600,
            check=False,
        )
    if proc.returncode != 0:
        tail = log_path.read_text(errors="replace")[-5000:]
        raise RuntimeError(f"AMICA exited {proc.returncode}:\n{tail}")
    echoes = verify_log(log_path, require_loads=indir is not None)
    components, hashes = verify_outputs(outdir)
    return {
        "binary_exit_code": proc.returncode,
        "effective_components": components,
        "runtime_thresholds": echoes,
        "loaded_all_parameters": bool(indir is not None),
        "output_sha256": hashes,
        "log_sha256": sha256(log_path),
    }


def infer_components(checkpoint: Path) -> int:
    path = checkpoint / "W"
    if not path.is_file() or path.stat().st_size % 8:
        raise ValueError("Checkpoint W is missing or malformed")
    values = path.stat().st_size // 8
    n = int(round(np.sqrt(values)))
    if n * n != values or n < 1:
        raise ValueError("Checkpoint W is not square")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--stage-iterations", type=int, default=25)
    args = parser.parse_args()
    binary, work = args.binary.resolve(), args.work_dir.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(binary)
    if args.threads < 1 or args.stage_iterations < 1:
        raise ValueError("threads and stage-iterations must be positive")
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {work}")
    work.mkdir(parents=True, exist_ok=True)

    # Deterministic synthetic average-referenced matrix. No OpenNeuro files
    # or participant-derived material are read in this workflow.
    rng = np.random.default_rng(20261224)
    channels, samples = 63, 25_000
    matrix = rng.standard_normal((channels, samples)) * 5.0
    matrix -= matrix.mean(axis=0, keepdims=True)
    fdt = work / "synthetic_average_reference.fdt"
    np.asarray(matrix, dtype="<f4", order="F").ravel(order="F").tofile(fdt)

    phase_1 = invoke(
        binary, fdt, work / "phase-1", args.threads,
        args.stage_iterations, None,
    )
    phase_2 = invoke(
        binary, fdt, work / "phase-2", args.threads,
        args.stage_iterations, work / "phase-1",
    )
    summary = {
        "test_type": "synthetic_amica_warm_start_loader_smoke",
        "status": "warm_start_loader_smoke_pass",
        "upstream_amica_commit": AMICA_COMMIT,
        "binary_sha256": sha256(binary),
        "synthetic_input_sha256": sha256(fdt),
        "synthetic_input_shape": [channels, samples],
        "threads": args.threads,
        "phase_iterations": args.stage_iterations,
        "phase_1": phase_1,
        "phase_2": phase_2,
        "all_8_warm_start_parameters_loaded": phase_2["loaded_all_parameters"],
        "sphering_recomputed_from_same_input": True,
        "optimizer_state_restored": False,
        "numerical_equivalence_to_uninterrupted_run_claimed": False,
        "amica_convergence_claimed": False,
        "participant_data_used": False,
        "raw_eeg_fetched": False,
        "scientific_eeg_result": False,
        "confirmatory_model_ready": False,
    }
    print(json.dumps(summary, indent=2))
    (work / "warmstart_smoke_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
