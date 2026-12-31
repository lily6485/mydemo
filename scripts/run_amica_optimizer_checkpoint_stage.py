#!/usr/bin/env python3
"""Run one AMICA stage with exact optimizer-state checkpoint/resume support.

The pinned AMICA estimator is retained. The source patch adds serialization of
iteration coordinates, optimizer counters/rates, likelihood history, and the
Fortran RNG state. A resumed phase is accepted only when the previous checkpoint
has a complete, matching state bundle. Fresh runs use a deterministic,
participant-specific seed. This runner never downloads EEG; it consumes the
already prepared microvolt FDT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

# When invoked as `python scripts/run_amica_optimizer_checkpoint_stage.py`,
# Python places only the scripts directory at sys.path[0]. Add the public
# repository root so the sibling research modules resolve deterministically.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.patch_amica_checkpoint_support import apply_patch, patch_leave_iteration, patch_rng_restore_at_optimizer_boundary
from scripts.run_amica_binary_stage import (
    AMICA_COMMIT,
    DATASET_COMMIT,
    THRESHOLDS,
    parse_log,
    sha256,
    validate_prepared_input,
)

TOTAL_ITERATION_CAP_DEFAULT = 100_000
CHECKPOINT_FIELDS = {
    "completed_iter", "numeigs", "sldet", "numrej", "numdecs", "numincs",
    "numrestarts", "lrate", "lrate0", "rholrate", "rholrate0", "newtrate",
}
FLOAT_FILES = ("A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta", "rho", "LL")


def participant_seed(participant_id: str, dataset_commit: str = DATASET_COMMIT) -> int:
    if not re.fullmatch(r"sub-\d{3}", participant_id):
        raise ValueError(f"Invalid BIDS participant ID: {participant_id}")
    digest = hashlib.sha256(
        f"amica-checkpoint-seed-v1|{participant_id}|{dataset_commit}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:4], "big") % 1_000_000_000 + 1


def patch_initial_random_seed(source_dir: Path, seed: int) -> None:
    if not (1 <= seed <= 1_000_000_000):
        raise ValueError("random seed must be in 1..1,000,000,000")
    source_path = source_dir / "amica17.f90"
    source = source_path.read_text(encoding="utf-8")
    old = "call random_seed(PUT = c1 * (myrank+1) * (seed+myrank+1))"
    if source.count(old) != 1:
        raise ValueError("Pinned AMICA source RNG seed anchor was not found exactly once")
    replacement = f"""block
integer :: checkpoint_seed_size, checkpoint_seed_i
integer, allocatable :: checkpoint_seed(:)
call random_seed(size=checkpoint_seed_size)
allocate(checkpoint_seed(checkpoint_seed_size))
do checkpoint_seed_i = 1,checkpoint_seed_size
   checkpoint_seed(checkpoint_seed_i) = modulo({seed} + 37*(myrank+1) + 104729*checkpoint_seed_i, 2147483646) + 1
end do
call random_seed(put=checkpoint_seed)
deallocate(checkpoint_seed)
end block"""
    source_path.write_text(source.replace(old, replacement, 1), encoding="utf-8")


def choose_checkpoint_patch_profile(
    expected_hashes: dict[str, str] | None,
    candidate_hashes: dict[str, dict[str, str]],
) -> str:
    """Select only a source patch whose exact files match the archived checkpoint."""
    if expected_hashes is None:
        return "current"
    for profile in ("current", "legacy", "legacy_counter_migrated"):
        if candidate_hashes.get(profile) == expected_hashes:
            return profile
    raise ValueError(
        "No supported AMICA source-patch profile exactly matches the checkpoint "
        f"fingerprint; candidates={candidate_hashes}, expected={expected_hashes}"
    )


def prepare_patched_source_profiles(
    upstream_source_dir: Path, build_dir: Path, seed: int
) -> tuple[dict[str, Path], dict[str, dict[str, str]]]:
    """Build fingerprints for current, exact legacy, and counter-only migrated patches."""
    source_files = (
        "amica17.f90", "amica17_header.f90", "funmod2.f90", "vrda_gnu_compat.f90"
    )
    variants = {
        "current": (True, True),
        "legacy": (False, False),
        "legacy_counter_migrated": (False, True),
    }
    candidate_dirs: dict[str, Path] = {}
    candidate_hashes: dict[str, dict[str, str]] = {}
    for profile, (terminal_fix, counter_fix) in variants.items():
        candidate_dir = build_dir / f"patched-amica-source-{profile}"
        apply_patch(
            upstream_source_dir, candidate_dir,
            terminal_iteration_checkpoint_fix=terminal_fix,
            likelihood_counter_fix=counter_fix,
        )
        patch_initial_random_seed(candidate_dir, seed)
        write_gnu_vector_math_compat(candidate_dir)
        candidate_dirs[profile] = candidate_dir
        candidate_hashes[profile] = {
            name: sha256(candidate_dir / name)
            for name in source_files if (candidate_dir / name).is_file()
        }
    # The migration profile is permitted to differ from legacy only at the
    # exact min_dll counter block; every other patched source byte must match.
    old_text = (candidate_dirs["legacy"] / "amica17.f90").read_text(encoding="utf-8")
    new_text = (candidate_dirs["legacy_counter_migrated"] / "amica17.f90").read_text(encoding="utf-8")
    from scripts.patch_amica_checkpoint_support import patch_likelihood_increment_counter
    if patch_likelihood_increment_counter(old_text) != new_text:
        raise ValueError("Legacy checkpoint migration source differs outside the LL counter patch")
    for name in source_files:
        if name != "amica17.f90" and candidate_hashes["legacy"][name] != candidate_hashes["legacy_counter_migrated"][name]:
            raise ValueError(f"Legacy migration unexpectedly changes source module {name}")
    return candidate_dirs, candidate_hashes


def prepare_patched_source(
    upstream_source_dir: Path,
    build_dir: Path,
    seed: int,
    expected_hashes: dict[str, str] | None,
) -> tuple[Path, dict[str, str], str]:
    """Recreate the exact source patch used by a checkpoint before compiling."""
    candidate_dirs, candidate_hashes = prepare_patched_source_profiles(
        upstream_source_dir, build_dir, seed
    )
    selected = choose_checkpoint_patch_profile(expected_hashes, candidate_hashes)
    return candidate_dirs[selected], candidate_hashes[selected], selected


def write_gnu_vector_math_compat(source_dir: Path) -> None:
    """Supply exact elementwise standard double-precision log/exp calls for GNU builds."""
    code = """subroutine vrda_log(n, x, y)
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
    (source_dir / "vrda_gnu_compat.f90").write_text(code, encoding="utf-8")


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
            check=False, text=True,
        )
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-12_000:]
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n{tail}"
        )


LEGACY_RUNNER_IMAGE_OS = "ubuntu26"
LEGACY_RUNNER_IMAGE_VERSIONS = {"20261214.36", "20261214.36.1"}
LEGACY_BUILD_PACKAGES = {
    "gfortran": "4:15.2.0-5ubuntu1",
    "libopenblas0-pthread": "0.3.32+ds-5",
    "libopenmpi40": "5.0.10-1",
    "binutils": "2.46-3ubuntu2.1",
}


def normalize_linked_libraries(lines: list[str]) -> list[str]:
    """Remove process-specific ASLR addresses from ldd output."""
    normalized = [
        re.sub(r"\s+\(0x[0-9a-fA-F]+\)$", "", line.strip())
        for line in lines
        if line.strip()
    ]
    return sorted(normalized)


def current_build_packages() -> dict[str, str]:
    packages = {}
    for package in LEGACY_BUILD_PACKAGES:
        version = subprocess.run(
            ["dpkg-query", "-W", "-f=${Version}", package],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if not version:
            raise RuntimeError(f"Cannot determine installed build package version: {package}")
        packages[package] = version
    return packages


def validate_legacy_checkpoint_build_environment(build_info: dict[str, Any]) -> None:
    """Migrate old ASLR-sensitive ldd hashes only in the verified original image."""
    image_os = build_info.get("runner_image_os")
    image_version = build_info.get("runner_image_version")
    if image_os != LEGACY_RUNNER_IMAGE_OS or image_version not in LEGACY_RUNNER_IMAGE_VERSIONS:
        raise ValueError(
            "Legacy checkpoint has an ASLR-sensitive linked-library hash; "
            "exact migration requires the original pinned runner image "
            f"{LEGACY_RUNNER_IMAGE_OS}/{sorted(LEGACY_RUNNER_IMAGE_VERSIONS)}, got "
            f"{image_os}/{image_version}"
        )
    packages = build_info.get("build_packages", {})
    if packages != LEGACY_BUILD_PACKAGES:
        raise ValueError(
            "Legacy checkpoint linked-library migration requires the exact "
            f"original build package versions; got {packages}"
        )


def compile_checkpoint_binary(
    source_dir: Path, binary: Path, compiler: str, env: dict[str, str]
) -> dict[str, Any]:
    source_dir.mkdir(parents=True, exist_ok=True)
    write_gnu_vector_math_compat(source_dir)
    flags = ["-O2", "-fopenmp", "-cpp", "-ffree-line-length-none", "-fallow-argument-mismatch"]
    commands = [
        [compiler, *flags, "-c", "funmod2.f90", "-o", "funmod2.o"],
        [compiler, *flags, "-c", "amica17.f90", "-o", "amica17.o"],
        [compiler, *flags, "-c", "vrda_gnu_compat.f90", "-o", "vrda_gnu_compat.o"],
        [compiler, "-fopenmp", "amica17.o", "funmod2.o", "vrda_gnu_compat.o",
         "-lopenblas", "-o", str(binary)],
    ]
    logs = []
    for index, command in enumerate(commands, start=1):
        log = source_dir / f"compile-step-{index}.log"
        run_logged(command, source_dir, env, log)
        logs.append({"command": command, "log": log.name, "log_sha256": sha256(log)})
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(f"Checkpoint-capable AMICA binary was not created: {binary}")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout.splitlines()[0]
    linked_libraries_raw = subprocess.run(
        ["ldd", str(binary)], check=True, capture_output=True, text=True
    ).stdout.strip().splitlines()
    linked_libraries = normalize_linked_libraries(linked_libraries_raw)
    image_os = os.environ.get("ImageOS")
    image_version = os.environ.get("ImageVersion")
    packages = current_build_packages()
    return {
        "compiler": compiler,
        "compiler_version": compiler_version,
        "flags": flags,
        "binary_bytes": binary.stat().st_size,
        "binary_sha256": sha256(binary),
        "linked_libraries": linked_libraries,
        "linked_libraries_sha256": hashlib.sha256("\\n".join(linked_libraries).encode()).hexdigest(),
        "linked_libraries_raw_sha256": hashlib.sha256("\\n".join(linked_libraries_raw).encode()).hexdigest(),
        "linked_libraries_fingerprint_version": 2,
        "runner_image_os": image_os,
        "runner_image_version": image_version,
        "build_packages": packages,
        "compile_steps": logs,
    }


def parse_checkpoint_state(path: Path) -> dict[str, str]:
    state: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        bits = line.split()
        if len(bits) != 2 or bits[0] in state:
            raise ValueError(f"Malformed optimizer checkpoint state line: {line!r}")
        state[bits[0]] = bits[1]
    if set(state) != CHECKPOINT_FIELDS:
        raise ValueError(f"Optimizer checkpoint fields mismatch: {set(state) ^ CHECKPOINT_FIELDS}")
    completed = int(state["completed_iter"])
    numeigs = int(state["numeigs"])
    if completed < 1 or numeigs < 1:
        raise ValueError("Invalid completed iteration or retained dimension in checkpoint")
    for key in ("sldet", "lrate", "lrate0", "rholrate", "rholrate0", "newtrate"):
        if not math.isfinite(float(state[key])):
            raise ValueError(f"Non-finite optimizer state value: {key}")
    return state



def recompute_min_dll_counter(ll: np.ndarray, completed: int, min_dll: float) -> int:
    """Recompute AMICA's consecutive small, non-negative LL-increment counter."""
    if completed < 2 or completed > ll.size or not math.isfinite(min_dll) or min_dll <= 0:
        raise ValueError("Invalid LL history length or min_dll threshold for migration")
    prefix = np.asarray(ll[:completed], dtype=np.float64)
    if not np.isfinite(prefix).all() or np.any(prefix == 0.0):
        raise ValueError("Cannot migrate checkpoint with damaged LL history")
    counter = 0
    for delta in np.diff(prefix):
        if 0.0 <= float(delta) < min_dll:
            counter += 1
        else:
            counter = 0
    return counter


def migrate_legacy_likelihood_checkpoint(
    source: Path,
    destination: Path,
    *,
    participant_id: str,
    input_sha: str,
    total_cap: int,
    legacy_source_hashes: dict[str, str],
    migrated_source_hashes: dict[str, str],
) -> dict[str, Any]:
    """Copy and reclassify only a verified legacy false min_dll stop.

    The source checkpoint is never modified. The destination changes only the
    numincs state field, convergence classification, and migration/audit
    metadata. Model arrays, LL history, optimizer scalars other than numincs,
    and Fortran RNG bytes must remain identical.
    """
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite migration destination: {destination}")
    summary_path = source / "amica_stage_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Legacy checkpoint lacks amica_stage_summary.json")
    original_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    required = {
        "participant_id": participant_id,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "amica_input_sha256": input_sha,
        "optimizer_checkpoint_mode": "exact_state_v1",
        "optimizer_checkpoint_version": 1,
        "total_iteration_cap": total_cap,
        "checkpoint_patch_profile": "legacy",
        "convergence_criteria_met": True,
        "stop_reason": "likelihood_increment_threshold",
        "legacy_terminal_iteration_reconciled": True,
    }
    for key, expected in required.items():
        if original_summary.get(key) != expected:
            raise ValueError(f"Legacy migration provenance mismatch: {key}")
    if original_summary.get("patched_source_sha256") != legacy_source_hashes:
        raise ValueError("Legacy migration refused: original patched-source SHA-256 fingerprint mismatch")

    manifest_path = source / "sha256_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Legacy checkpoint lacks SHA-256 manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, digest in manifest.items():
        path = source / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Legacy checkpoint SHA-256 validation failed for {name}")

    state_path = source / "checkpoint_state.txt"
    rng_path = source / "checkpoint_rng_state.txt"
    if not state_path.is_file() or not rng_path.is_file():
        raise FileNotFoundError("Legacy checkpoint lacks optimizer or RNG state")
    if sha256(state_path) != original_summary.get("checkpoint_state_sha256"):
        raise ValueError("Legacy checkpoint state does not match its archived SHA-256")
    if sha256(rng_path) != original_summary.get("checkpoint_rng_state_sha256"):
        raise ValueError("Legacy checkpoint RNG state does not match its archived SHA-256")
    state = parse_checkpoint_state(state_path)
    completed = int(state["completed_iter"])
    if completed != int(original_summary.get("optimizer_iteration_end", -1)):
        raise ValueError("Legacy migration iteration does not match archived summary")
    if completed != int(original_summary.get("cumulative_stage_iteration_count", -1)):
        raise ValueError("Legacy migration iteration does not match cumulative stage count")
    ll_path = source / "LL"
    if not ll_path.is_file() or ll_path.stat().st_size != total_cap * 8:
        raise ValueError("Legacy checkpoint LL history has unexpected length")
    ll = np.fromfile(ll_path, dtype="<f8")
    if np.any(ll[completed:] != 0.0):
        raise ValueError("Legacy checkpoint LL history has non-empty tail")
    thresholds = original_summary.get("runtime_thresholds", {})
    min_dll = float(thresholds.get("min dll", float("nan")))
    recomputed = recompute_min_dll_counter(ll, completed, min_dll)
    maxincs = 5  # Pinned AMICA 1.7 source: integer :: numincs = 0, maxincs = 5
    old_numincs = int(state["numincs"])
    if old_numincs <= maxincs:
        raise ValueError("Legacy checkpoint does not contain the expected threshold-stop counter")
    if recomputed > maxincs:
        raise ValueError(
            "Recomputed LL history still satisfies the original min_dll stop condition; "
            "refusing to reclassify convergence"
        )

    shutil.copytree(source, destination)
    copied_state_path = destination / "checkpoint_state.txt"
    state_text = copied_state_path.read_text(encoding="ascii")
    updated_text, count = re.subn(
        r"(?m)^(numincs\s+)\S+(\s*)$",
        rf"\g<1>{recomputed}\g<2>",
        state_text,
        count=1,
    )
    if count != 1:
        raise ValueError("Cannot safely update exactly one numincs field in migration copy")
    copied_state_path.write_text(updated_text, encoding="ascii")
    new_state = parse_checkpoint_state(copied_state_path)
    if any(new_state[key] != state[key] for key in CHECKPOINT_FIELDS if key != "numincs"):
        raise ValueError("Migration changed optimizer state outside numincs")

    audit = {
        "schema": "amica-legacy-likelihood-counter-migration-v1",
        "source_checkpoint_sha256_manifest": sha256(manifest_path),
        "source_summary_sha256": sha256(summary_path),
        "source_state_sha256": sha256(state_path),
        "source_rng_sha256": sha256(rng_path),
        "legacy_source_fingerprint_verified": True,
        "old_binary_sha256": original_summary.get("optimizer_binary_sha256"),
        "source_patch_profile": "legacy",
        "migrated_patch_profile": "legacy_counter_migrated",
        "legacy_source_sha256": legacy_source_hashes,
        "migrated_source_sha256": migrated_source_hashes,
        "counter_rule": "count consecutive deltas where 0 <= LL[i]-LL[i-1] < min_dll; otherwise reset to 0",
        "min_dll": min_dll,
        "maxincs": maxincs,
        "old_numincs": old_numincs,
        "recomputed_numincs": recomputed,
        "old_convergence_criteria_met": True,
        "new_convergence_criteria_met": False,
        "model_and_rng_files_preserved": True,
    }
    summary = original_summary
    summary["optimizer_state_values"]["numincs"] = str(recomputed)
    summary["checkpoint_state_sha256"] = sha256(copied_state_path)
    summary["output_sha256"]["checkpoint_state.txt"] = sha256(copied_state_path)
    summary["patched_source_sha256"] = migrated_source_hashes
    summary["checkpoint_patch_profile"] = "legacy_counter_migrated"
    summary["convergence_criteria_met"] = False
    summary["fit_usable_for_component_review"] = False
    summary["stop_reason"] = "legacy_likelihood_increment_false_positive_reclassified"
    summary["checkpoint_migration"] = audit
    (destination / "amica_stage_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    manifest["checkpoint_state.txt"] = sha256(copied_state_path)
    (destination / "sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    runtime_manifest_path = destination / "runtime_manifest.json"
    if runtime_manifest_path.is_file():
        runtime_manifest = json.loads(runtime_manifest_path.read_text(encoding="utf-8"))
        runtime_manifest["patched_source_sha256"] = migrated_source_hashes
        runtime_manifest["checkpoint_migration"] = audit
        runtime_manifest_path.write_text(
            json.dumps(runtime_manifest, indent=2) + "\n", encoding="utf-8"
        )
    for name in ("A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta", "rho",
                 "LL", "comp_list", "checkpoint_rng_state.txt"):
        if sha256(source / name) != sha256(destination / name):
            raise ValueError(f"Migration unexpectedly changed protected checkpoint file {name}")
    return audit

def parse_fortran_rng_state(path: Path) -> list[int]:
    """Read GNU Fortran DEFAULT INTEGER RNG words without changing their bit patterns."""
    rng_lines = path.read_text(encoding="ascii").splitlines()
    if not rng_lines:
        raise ValueError("Malformed Fortran RNG checkpoint")
    try:
        rng_size = int(rng_lines[0])
    except ValueError as exc:
        raise ValueError("Malformed Fortran RNG checkpoint size") from exc
    if rng_size < 1 or len(rng_lines) != rng_size + 1:
        raise ValueError("Malformed Fortran RNG checkpoint")
    try:
        rng_values = [int(value.strip()) for value in rng_lines[1:]]
    except ValueError as exc:
        raise ValueError("Fortran RNG checkpoint contains a non-integer state value") from exc
    # GNU Fortran DEFAULT INTEGER is signed 32-bit. RANDOM_SEED(GET=...) can
    # legitimately emit negative decimal words when the high bit is set.
    # Preserve these words exactly; reject only values outside INTEGER range.
    int32_min, int32_max = -(2**31), 2**31 - 1
    if any(value < int32_min or value > int32_max for value in rng_values):
        raise ValueError("Fortran RNG checkpoint state value is outside signed 32-bit DEFAULT INTEGER range")
    return rng_values


def validate_resume_restore_log(log_text: str, start_iter: int) -> None:
    """Validate exact-state restore markers despite Fortran list-directed spacing."""
    ll_restored = re.search(
        rf"Restored LL prefix through iteration\s+{start_iter}(?:\D|$)",
        log_text,
    ) is not None
    rng_restored = "Restored AMICA RNG checkpoint" in log_text
    if not ll_restored or not rng_restored:
        raise RuntimeError(
            "AMICA exact-state restore markers incomplete: "
            f"LL_history_restored={ll_restored}, RNG_state_restored={rng_restored}; "
            "Fortran list-directed integer output may contain variable whitespace. "
            f"Relevant log tail:\n{log_text[-8000:]}"
        )


def validate_previous_checkpoint(
    indir: Path, participant_id: str, input_sha: str, total_cap: int, n_channels: int
) -> tuple[int, dict[str, str]]:
    summary_path = indir / "amica_stage_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Previous checkpoint lacks amica_stage_summary.json")
    previous = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_meta = {
        "participant_id": participant_id,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "amica_input_sha256": input_sha,
        "convergence_criteria_met": False,
        "optimizer_checkpoint_mode": "exact_state_v1",
        "total_iteration_cap": total_cap,
    }
    for key, expected in expected_meta.items():
        if previous.get(key) != expected:
            raise ValueError(f"Previous optimizer checkpoint provenance mismatch: {key}")
    required_sizes = {
        "A": None, "W": None, "S": None, "mean": None, "c": None, "gm": None,
        "alpha": None, "mu": None, "sbeta": None, "rho": None, "LL": total_cap * 8,
        "comp_list": None,
    }
    missing = [name for name in required_sizes if not (indir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Previous exact checkpoint lacks files: {missing}")
    for name, size in required_sizes.items():
        p = indir / name
        if size is not None and p.stat().st_size != size:
            raise ValueError(f"Checkpoint file {name} has unexpected byte size")
        if p.stat().st_size == 0:
            raise ValueError(f"Checkpoint file {name} is empty")
    w = indir / "W"
    n_components = math.isqrt(w.stat().st_size // 8)
    if n_components < 1 or n_components * n_components * 8 != w.stat().st_size:
        raise ValueError("Previous checkpoint W is not a square float64 matrix")
    state_path = indir / "checkpoint_state.txt"
    rng_path = indir / "checkpoint_rng_state.txt"
    if not state_path.is_file() or not rng_path.is_file():
        raise FileNotFoundError("Exact optimizer continuation requires both state and RNG files")
    state = parse_checkpoint_state(state_path)
    if int(state["numeigs"]) != n_components:
        raise ValueError("Checkpoint numeigs does not match the saved W dimension")
    rng_values = parse_fortran_rng_state(rng_path)
    ll = np.fromfile(indir / "LL", dtype="<f8")
    completed = int(state["completed_iter"])
    if ll.size != total_cap or completed > total_cap:
        raise ValueError("Previous LL array is incompatible with the fixed total iteration cap")
    if int(previous.get("cumulative_stage_iteration_count", -1)) != completed:
        raise ValueError("Checkpoint state iteration does not match the archived cumulative counter")
    if int(previous.get("optimizer_iteration_end", -1)) != completed:
        raise ValueError("Checkpoint state iteration does not match archived optimizer_iteration_end")
    if previous.get("optimizer_checkpoint_version") != 1:
        raise ValueError("Unsupported exact optimizer checkpoint version")
    if sorted(previous.get("optimizer_state_fields", [])) != sorted(CHECKPOINT_FIELDS):
        raise ValueError("Archived optimizer state field set is incomplete")
    if not np.isfinite(ll[:completed]).all() or np.any(ll[:completed] == 0.0):
        raise ValueError("Previous LL prefix is non-finite or contains zeros")
    if np.any(ll[completed:] != 0.0):
        raise ValueError("Previous LL tail after completed_iter is not empty")
    expected_sizes = {
        "A": n_components*n_components*8, "W": n_components*n_components*8,
        "S": n_channels*n_channels*8, "mean": n_channels*8,
        "c": n_components*8, "gm": 8,
        "alpha": 3*n_components*8, "mu": 3*n_components*8,
        "sbeta": 3*n_components*8, "rho": 3*n_components*8,
    }
    for name, size in expected_sizes.items():
        path = indir / name
        if path.stat().st_size != size:
            raise ValueError(f"Checkpoint array {name} has unexpected dimensions")
        if not np.isfinite(np.fromfile(path,dtype="<f8")).all():
            raise ValueError(f"Checkpoint array {name} contains non-finite values")
    comp_list = indir / "comp_list"
    if not comp_list.is_file() or comp_list.stat().st_size == 0:
        raise ValueError("Checkpoint component list is missing or empty")
    manifest_path = indir / "sha256_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Checkpoint hash manifest is missing")
    saved_hashes = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in (*expected_sizes.keys(), "LL", "comp_list", "checkpoint_state.txt", "checkpoint_rng_state.txt"):
        if saved_hashes.get(name) != sha256(indir / name):
            raise ValueError(f"Checkpoint SHA-256 validation failed for {name}")
    return n_components, state


def build_input_param(
    *,
    fdt: Path,
    outdir: Path,
    indir: Path | None,
    n_channels: int,
    n_samples: int,
    threads: int,
    total_cap: int,
    start_iter: int,
    end_iter: int,
    n_components: int,
    state: dict[str, str] | None,
) -> str:
    fdt, outdir = fdt.resolve(), outdir.resolve()
    if any(ch.isspace() for ch in str(fdt) + str(outdir)):
        raise ValueError("Pinned AMICA input.param parser does not support spaces in paths")
    if indir is not None and any(ch.isspace() for ch in str(indir.resolve())):
        raise ValueError("Pinned AMICA input.param parser does not support spaces in indir")
    if threads < 1 or threads > (os.cpu_count() or 1):
        raise ValueError("threads must fit within visible CPUs")
    if not (0 <= start_iter < end_iter <= total_cap):
        raise ValueError("Invalid AMICA global iteration interval")
    warm = indir is not None
    rows = [
        f"files {fdt}",
        f"outdir {outdir}{os.sep}",
        "block_size 128", "do_opt_block 0", "blk_min 16", "blk_step 16", "blk_max 128",
        "num_models 1", f"max_threads {threads}", "use_min_dll 1",
        "min_dll 0.000000000100", "use_grad_norm 1", "min_grad_norm 0.000000100000",
        "num_mix_comps 3", "pdftype 0", f"max_iter {total_cap}",
        f"segment_end_iter {end_iter}", f"resume_iter {start_iter}",
        "num_samples 1", f"data_dim {n_channels}", f"field_dim {n_samples}",
        "field_blocksize 1", "do_history 0", "histstep 10", "lrate 0.010000",
        "minlrate 0.000000010000", "mineig 0.000000001000", "lratefact 0.500000",
        "rholrate 0.050000", "rho0 1.500000", "minrho 1.000000", "maxrho 2.000000",
        "rholratefact 0.500000", "do_newton 1", "newt_start 50", "newt_ramp 10",
        "newtrate 1.000000", "do_reject 0", "numrej 10", "rejsig 3.000000",
        "rejstart 1", "rejint 3", "writestep 1000", "write_nd 0", "write_LLt 1",
        "decwindow 1", "max_decs 3", "fix_init 0", "update_A 1", "update_c 1",
        "update_gm 1", "update_alpha 1", "update_mu 1", "update_beta 1",
        "invsigmax 100.000000", "invsigmin 0.000000010000", "do_rho 1",
        "load_rej 0", f"load_A {1 if warm else 0}", f"load_c {1 if warm else 0}",
        f"load_gm {1 if warm else 0}", f"load_alpha {1 if warm else 0}",
        f"load_mu {1 if warm else 0}", f"load_beta {1 if warm else 0}",
        f"load_rho {1 if warm else 0}", f"load_comp_list {1 if warm else 0}",
        f"load_mean {1 if warm else 0}", f"load_sphere {1 if warm else 0}",
        "do_mean 1", "do_sphere 1", "doPCA 1", f"pcakeep {n_components}",
        "pcadb 30.000000", "byte_size 4", "doscaling 1", "scalestep 1",
    ]
    if warm:
        rows.append(f"indir {indir.resolve()}{os.sep}")
        if state is None:
            rows.append(f"resume_numeigs {n_components}")
        else:
            rows.extend([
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


def parse_last_iteration_record(log_text: str) -> dict[str, float | int]:
    pattern = re.compile(
        r"^\s*iter\s+(\d+)\s+lrate\s*=\s*([0-9.Ee+-]+)\s+"
        r"LL\s*=\s*([0-9.Ee+-]+)\s+nd\s*=\s*([0-9.Ee+-]+)"
    )
    matches = [pattern.match(line) for line in log_text.splitlines()]
    matches = [match for match in matches if match]
    if not matches:
        raise ValueError("AMICA log has no final iteration line with LL and nd")
    match = matches[-1]
    return {
        "iteration": int(match.group(1)),
        "learning_rate": float(match.group(2)),
        "log_likelihood": float(match.group(3)),
        "nd_update_norm": float(match.group(4)),
    }


def reconcile_legacy_terminal_iteration(
    state_path: Path,
    saved_state: dict[str, str],
    completed: int,
    patch_profile: str,
    converged: bool,
    stop_reason: str,
    last_iteration: dict[str, float | int],
    final_log_likelihood: float,
) -> tuple[bool, int | None]:
    """Align the legacy convergence-exit counter with the already evaluated LL.

    The legacy checkpoint patch exits after evaluating LL(iter), but before the
    normal update_params counter assignment. In that one exact case the saved
    model is the model whose LL was evaluated; only completed_iter lags by one.
    """
    saved_completed = int(saved_state["completed_iter"])
    if saved_completed == completed:
        return False, None
    legacy_convergence_exit = (
        patch_profile in {"legacy", "legacy_counter_migrated"}
        and converged
        and stop_reason in {"likelihood_increment_threshold", "gradient_norm_threshold"}
        and saved_completed == completed - 1
        and int(last_iteration["iteration"]) == completed
        and math.isclose(
            float(last_iteration["log_likelihood"]),
            final_log_likelihood,
            rel_tol=1e-8,
            abs_tol=1e-10,
        )
    )
    if not legacy_convergence_exit:
        raise ValueError(
            "Optimizer checkpoint iteration does not match LL history "
            f"(state={saved_completed}, LL={completed}, patch={patch_profile}, "
            f"converged={converged}, stop_reason={stop_reason}, "
            f"log_iteration={last_iteration['iteration']})"
        )
    text = state_path.read_text(encoding="ascii")
    updated, count = re.subn(
        r"(?m)^(\s*completed_iter\s+)\d+(\s*)$",
        rf"\g<1>{completed}\g<2>",
        text,
        count=1,
    )
    if count != 1:
        raise ValueError("Cannot safely reconcile legacy completed_iter field")
    state_path.write_text(updated, encoding="ascii")
    saved_state["completed_iter"] = str(completed)
    return True, saved_completed


def run(args: argparse.Namespace) -> dict[str, Any]:
    fdt, outdir = args.fdt.resolve(), args.output_dir.resolve()
    prep = json.loads(args.prep_json.read_text(encoding="utf-8"))
    input_info = validate_prepared_input(prep, fdt)
    participant_id = input_info["participant_id"]
    repo_root = Path(__file__).resolve().parents[1]
    if outdir == repo_root or repo_root in outdir.parents or repo_root in fdt.parents:
        raise ValueError("Keep FDT and AMICA results outside the public Git worktree")
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {outdir}")
    if not args.upstream_source_dir.is_dir():
        raise FileNotFoundError(args.upstream_source_dir)
    source_commit = subprocess.run(
        ["git", "-C", str(args.upstream_source_dir), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if source_commit != AMICA_COMMIT:
        raise ValueError(f"Upstream AMICA source is not pinned: {source_commit}")

    if args.stage_iterations < 1 or args.stage_iterations > 2500:
        raise ValueError("stage_iterations must be in 1..2500")
    if args.total_iteration_cap < 1 or args.total_iteration_cap > 100_000:
        raise ValueError("total_iteration_cap must be in 1..100000")
    seed = participant_seed(participant_id)
    outdir.mkdir(parents=True, exist_ok=True)
    build_dir = outdir / "build"
    build_dir.mkdir()

    previous = args.indir.resolve() if args.indir else None
    migration_audit: dict[str, Any] | None = None
    if previous is None:
        start_iter, n_components, state = 0, 62, None
        stage_index = 1
        previous_total = 0
        expected_patch_hashes = None
    else:
        original_summary = json.loads(
            (previous / "amica_stage_summary.json").read_text(encoding="utf-8")
        )
        expected_patch_hashes = original_summary.get("patched_source_sha256")
        candidate_dirs, candidate_hashes = prepare_patched_source_profiles(
            args.upstream_source_dir, build_dir, seed
        )
        selected_profile = choose_checkpoint_patch_profile(
            expected_patch_hashes, candidate_hashes
        )
        if selected_profile == "legacy":
            # A non-converged, max-iteration checkpoint from the exact legacy
            # source profile is not a false-positive convergence and must not
            # be forced through the min_dll migration path. Verify its saved
            # counter against the archived LL history, then resume it unchanged.
            if (
                original_summary.get("stop_reason") == "max_iter_or_unknown_exit"
                and original_summary.get("convergence_criteria_met") is False
            ):
                state_path = previous / "checkpoint_state.txt"
                ll_path = previous / "LL"
                if not state_path.is_file() or not ll_path.is_file():
                    raise ValueError("Non-converged legacy checkpoint lacks optimizer state or LL history")
                state = parse_checkpoint_state(state_path)
                completed = int(state["completed_iter"])
                if (
                    completed != int(original_summary.get("optimizer_iteration_end", -1))
                    or completed != int(original_summary.get("cumulative_stage_iteration_count", -1))
                ):
                    raise ValueError("Non-converged legacy checkpoint iteration provenance mismatch")
                ll = np.fromfile(ll_path, dtype="<f8")
                thresholds = original_summary.get("runtime_thresholds", {})
                min_dll = float(thresholds.get("min dll", float("nan")))
                recomputed = recompute_min_dll_counter(ll, completed, min_dll)
                if int(state["numincs"]) != recomputed:
                    raise ValueError(
                        "Non-converged legacy checkpoint numincs does not match recomputed LL history"
                    )
                print(
                    "LEGACY_NONCONVERGED_CHECKPOINT_VERIFIED_WITHOUT_MIGRATION "
                    f"completed_iter={completed} numincs={recomputed}",
                    flush=True,
                )
            else:
                if (
                    original_summary.get("stop_reason") != "likelihood_increment_threshold"
                    or original_summary.get("convergence_criteria_met") is not True
                ):
                    raise ValueError(
                        "Legacy AMICA checkpoint requires an explicit supported migration; "
                        "only verified legacy min_dll false-positive stops are currently migratable"
                    )
                migrated_previous = outdir / "_migrated_previous_checkpoint"
                migration_audit = migrate_legacy_likelihood_checkpoint(
                    previous, migrated_previous,
                    participant_id=participant_id,
                    input_sha=prep["amica_input_sha256"],
                    total_cap=args.total_iteration_cap,
                    legacy_source_hashes=candidate_hashes["legacy"],
                    migrated_source_hashes=candidate_hashes["legacy_counter_migrated"],
                )
                previous = migrated_previous
                expected_patch_hashes = candidate_hashes["legacy_counter_migrated"]
        n_components, state = validate_previous_checkpoint(
            previous, participant_id, prep["amica_input_sha256"], args.total_iteration_cap,
            input_info["n_channels"],
        )
        start_iter = int(state["completed_iter"])
        previous_summary = json.loads(
            (previous / "amica_stage_summary.json").read_text(encoding="utf-8")
        )
        stage_index = int(previous_summary["stage_index"]) + 1
        previous_total = int(previous_summary["cumulative_stage_iteration_count"])
    end_iter = min(start_iter + args.stage_iterations, args.total_iteration_cap)
    if end_iter <= start_iter:
        raise ValueError("No remaining optimizer iterations under the total cap")

    patched_source, patched_source_hashes, patch_profile = prepare_patched_source(
        args.upstream_source_dir, build_dir, seed, expected_patch_hashes
    )
    # Keep the archived source-profile fingerprint intact for migration checks,
    # then re-apply the saved RNG after all model/block initialization.
    patch_rng_restore_at_optimizer_boundary(patched_source)
    terminal_iteration_checkpoint_fix_applied = patch_profile == "legacy_counter_migrated"
    if terminal_iteration_checkpoint_fix_applied:
        source_path = patched_source / "amica17.f90"
        source_path.write_text(
            patch_leave_iteration(source_path.read_text(encoding="utf-8")),
            encoding="utf-8",
        )
    runtime_source_hashes = {
        name: sha256(patched_source / name) for name in patched_source_hashes
    }
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_DYNAMIC"] = "FALSE"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    binary = build_dir / "amica17-checkpoint"
    build_info = compile_checkpoint_binary(patched_source, binary, args.compiler, env)
    print(f"AMICA_CHECKPOINT_PATCH_PROFILE={patch_profile}", flush=True)
    print(f"AMICA_PATCHED_SOURCE_SHA256={json.dumps(patched_source_hashes, sort_keys=True)}", flush=True)
    print(f"AMICA_RUNTIME_SOURCE_SHA256={json.dumps(runtime_source_hashes, sort_keys=True)}", flush=True)
    if previous is not None:
        previous_summary = json.loads((previous / "amica_stage_summary.json").read_text(encoding="utf-8"))
        if int(previous_summary.get("random_seed", -1)) != seed:
            raise ValueError("Exact checkpoint participant seed mismatch")
        if int(previous_summary.get("threads", -1)) != args.threads:
            raise ValueError("Exact checkpoint OpenMP thread count differs from the previous stage")
        if migration_audit is not None:
            # The migration changes only the min_dll counter branch. The rebuilt
            # binary is therefore expected to differ; record its exact identity
            # in the copied checkpoint before enforcing all other build checks.
            previous_summary["optimizer_binary_sha256"] = build_info["binary_sha256"]
            previous_summary["runtime_source_sha256"] = runtime_source_hashes
            previous_summary["checkpoint_migration"]["new_binary_sha256"] = build_info["binary_sha256"]
            (previous / "amica_stage_summary.json").write_text(
                json.dumps(previous_summary, indent=2) + "\n", encoding="utf-8"
            )
            runtime_path = previous / "runtime_manifest.json"
            if runtime_path.is_file():
                runtime_manifest = json.loads(runtime_path.read_text(encoding="utf-8"))
                runtime_manifest["binary_sha256"] = build_info["binary_sha256"]
                runtime_manifest["runtime_source_sha256"] = runtime_source_hashes
                runtime_manifest["checkpoint_migration"] = previous_summary["checkpoint_migration"]
                runtime_path.write_text(
                    json.dumps(runtime_manifest, indent=2) + "\n", encoding="utf-8"
                )
            migration_audit = previous_summary["checkpoint_migration"]
        elif previous_summary.get("optimizer_binary_sha256") != build_info["binary_sha256"]:
            raise ValueError("Exact checkpoint binary SHA-256 differs from this public build")
        if previous_summary.get("patched_source_sha256") != patched_source_hashes:
            raise ValueError("Exact checkpoint patched source fingerprint differs from this build")
        if previous_summary.get("compiler_version") != build_info["compiler_version"]:
            raise ValueError("Exact checkpoint compiler version differs from the previous stage")
        if previous_summary.get("linked_libraries_fingerprint_version") == 2:
            if previous_summary.get("linked_libraries_sha256") != build_info["linked_libraries_sha256"]:
                raise ValueError("Exact checkpoint linked library fingerprint differs from the previous stage")
            if previous_summary.get("runner_image_os") != build_info["runner_image_os"]:
                raise ValueError("Exact checkpoint runner image OS differs from the previous stage")
            expected_packages = previous_summary.get("build_packages", {})
            current_packages = build_info.get("build_packages", {})
            package_names = sorted(set(expected_packages) | set(current_packages))
            package_diff = {
                name: {
                    "checkpoint": expected_packages.get(name),
                    "current": current_packages.get(name),
                    "status": (
                        "match" if expected_packages.get(name) == current_packages.get(name)
                        else "missing_from_checkpoint" if name not in expected_packages
                        else "missing_from_runner" if name not in current_packages
                        else "version_mismatch"
                    ),
                }
                for name in package_names
                if expected_packages.get(name) != current_packages.get(name)
            }
            print(
                "CHECKPOINT_BUILD_PACKAGE_VERSION_DIFF="
                + json.dumps({
                    "checkpoint_packages": expected_packages,
                    "current_packages": current_packages,
                    "differences": package_diff,
                }, sort_keys=True),
                flush=True,
            )
            if package_diff:
                raise ValueError(
                    "Exact checkpoint build package versions differ from the previous stage; "
                    f"per_package_diff={json.dumps(package_diff, sort_keys=True)}"
                )
            if previous_summary.get("runner_image_version") != build_info["runner_image_version"]:
                # Hosted runner image labels are mutable. For fingerprint-v2
                # checkpoints, exact binary SHA, normalized linked-library SHA,
                # compiler and package versions above provide the reproducible
                # ABI/build identity; record the image-label drift, do not treat
                # the label alone as a binary incompatibility.
                print(
                    "RUNNER_IMAGE_VERSION_LABEL_CHANGED_BUT_EXACT_BUILD_AND_LIBRARY_FINGERPRINTS_MATCH "
                    f"previous={previous_summary.get('runner_image_version')} "
                    f"current={build_info['runner_image_version']}",
                    flush=True,
                )
        else:
            validate_legacy_checkpoint_build_environment(build_info)
            print(
                "LEGACY_LINKED_LIBRARY_FINGERPRINT_MIGRATION=verified-original-image-and-packages",
                flush=True,
            )

    param = outdir / "input.param"
    param.write_text(
        build_input_param(
            fdt=fdt, outdir=outdir, indir=previous, n_channels=input_info["n_channels"],
            n_samples=input_info["n_samples"], threads=args.threads,
            total_cap=args.total_iteration_cap, start_iter=start_iter,
            end_iter=end_iter, n_components=n_components, state=state,
        ),
        encoding="ascii",
    )
    log_path = outdir / "amica_run.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            ["mpirun", "--bind-to", "none", "-np", "1", str(binary), str(param)],
            cwd=outdir, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    if proc.returncode:
        raise RuntimeError(f"Patched AMICA binary exited {proc.returncode}; inspect {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    converged, stop_reason, echoes, load_checks = parse_log(log_text)

    if previous is not None:
        expected_loads = ("A", "c", "gm", "alpha", "mu", "sbeta", "rho", "mean", "S_loaded")
        missing = [name for name in expected_loads if not load_checks.get(name)]
        if missing:
            raise RuntimeError(f"AMICA exact checkpoint did not load expected model state: {missing}")
    if state is not None:
        validate_resume_restore_log(log_text, start_iter)

    state_path = outdir / "checkpoint_state.txt"
    rng_path = outdir / "checkpoint_rng_state.txt"
    if not state_path.is_file() or not rng_path.is_file():
        raise FileNotFoundError("AMICA did not write both optimizer-state and RNG checkpoints")
    saved_state = parse_checkpoint_state(state_path)
    ll_path = outdir / "LL"
    if not ll_path.is_file() or ll_path.stat().st_size != args.total_iteration_cap * 8:
        raise ValueError("AMICA LL file is missing or does not preserve the fixed total-cap length")
    ll = np.fromfile(ll_path, dtype="<f8")
    nonzero = np.flatnonzero(np.isfinite(ll) & (ll != 0.0))
    if not nonzero.size:
        raise ValueError("AMICA LL has no nonzero finite iterations")
    completed = int(nonzero[-1] + 1)
    if completed <= start_iter:
        raise ValueError("AMICA LL history does not advance beyond the restored checkpoint")
    last_iteration = parse_last_iteration_record(log_text)
    if int(last_iteration["iteration"]) != completed:
        raise ValueError(
            f"Final AMICA log iteration {last_iteration['iteration']} differs from LL history {completed}"
        )
    final_log_likelihood = float(ll[nonzero[-1]])
    if not math.isclose(
        final_log_likelihood, float(last_iteration["log_likelihood"]),
        rel_tol=1e-8, abs_tol=1e-10,
    ):
        raise ValueError("Final AMICA log likelihood differs from the LL file")
    legacy_terminal_iteration_reconciled, state_iter_before_reconciliation = (
        reconcile_legacy_terminal_iteration(
            state_path, saved_state, completed, patch_profile, converged,
            stop_reason, last_iteration, final_log_likelihood,
        )
    )
    if np.any(~np.isfinite(ll[:completed])) or np.any(ll[:completed] == 0.0):
        raise ValueError("AMICA LL prefix is non-finite or contains zero")
    if np.any(ll[completed:] != 0.0):
        raise ValueError("AMICA LL tail after completed iterations is not empty")
    if int(saved_state["numeigs"]) != n_components:
        raise ValueError("Saved optimizer state has unexpected numeigs")

    expected_sizes = {
        "A": n_components * n_components * 8,
        "W": n_components * n_components * 8,
        "S": input_info["n_channels"] * input_info["n_channels"] * 8,
        "mean": input_info["n_channels"] * 8,
        "c": n_components * 8,
        "gm": 8,
        "alpha": 3 * n_components * 8,
        "mu": 3 * n_components * 8,
        "sbeta": 3 * n_components * 8,
        "rho": 3 * n_components * 8,
    }
    hashes: dict[str, str] = {
        "input.param": sha256(param),
        "amica_run.log": sha256(log_path),
        "LL": sha256(ll_path),
        "checkpoint_state.txt": sha256(state_path),
        "checkpoint_rng_state.txt": sha256(rng_path),
        "comp_list": sha256(outdir / "comp_list"),
    }
    for name, size in expected_sizes.items():
        p = outdir / name
        if not p.is_file() or p.stat().st_size != size:
            raise ValueError(f"Missing/malformed AMICA output {name}")
        values = np.fromfile(p, dtype="<f8")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in AMICA output {name}")
        hashes[name] = sha256(p)
    if not (outdir / "comp_list").is_file() or (outdir / "comp_list").stat().st_size == 0:
        raise ValueError("AMICA output comp_list is missing")

    if migration_audit is not None and previous == outdir / "_migrated_previous_checkpoint":
        # The migration copy was used as the exact resume input; retain its
        # provenance in the new summary but avoid duplicating large model files.
        shutil.rmtree(previous)

    total_completed = previous_total + (completed - start_iter)
    summary = {
        "participant_id": participant_id,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "sampling_rate_hz": input_info["sampling_rate_hz"],
        "recording_duration_seconds": input_info["duration_seconds"],
        "n_samples": input_info["n_samples"],
        "n_channels": input_info["n_channels"],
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
        "optimizer_checkpoint_mode": "exact_state_v1",
        "optimizer_checkpoint_version": 1,
        "optimizer_iteration_start": start_iter,
        "optimizer_iteration_end": completed,
        "optimizer_state_restored": state is not None,
        "checkpoint_patch_profile": patch_profile,
        "checkpoint_migration": migration_audit,
        "legacy_terminal_iteration_reconciled": legacy_terminal_iteration_reconciled,
        "checkpoint_state_completed_iter_before_reconciliation": state_iter_before_reconciliation,
        "parameter_warm_start_only": False,
        "parameter_only_bootstrap": False,
        "fresh_initialization": previous is None,
        "random_seed": seed,
        "max_iter_per_stage": args.stage_iterations,
        "total_iteration_cap": args.total_iteration_cap,
        "threads": args.threads,
        "runtime_thresholds": echoes,
        "stage_index": stage_index,
        "stage_iterations_completed": completed - start_iter,
        "cumulative_stage_iteration_count": total_completed,
        "checkpoint_state_sha256": hashes["checkpoint_state.txt"],
        "checkpoint_rng_state_sha256": hashes["checkpoint_rng_state.txt"],
        "optimizer_state_fields": sorted(CHECKPOINT_FIELDS),
        "optimizer_state_values": saved_state,
        "optimizer_binary_sha256": build_info["binary_sha256"],
        "compiler_version": build_info["compiler_version"],
        "compile_flags": build_info["flags"],
        "linked_libraries_sha256": build_info["linked_libraries_sha256"],
        "linked_libraries_raw_sha256": build_info["linked_libraries_raw_sha256"],
        "linked_libraries_fingerprint_version": 2,
        "linked_libraries": build_info["linked_libraries"],
        "runner_image_os": build_info["runner_image_os"],
        "runner_image_version": build_info["runner_image_version"],
        "build_packages": build_info["build_packages"],
        "patched_source_sha256": patched_source_hashes,
        "runtime_source_sha256": runtime_source_hashes,
        "terminal_iteration_checkpoint_fix_applied": terminal_iteration_checkpoint_fix_applied,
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
    (outdir / "amica_stage_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (outdir / "runtime_manifest.json").write_text(json.dumps({
        "upstream_amica_commit": AMICA_COMMIT,
        "optimizer_checkpoint_mode": "exact_state_v1",
        "random_seed": seed,
        "compiler": build_info["compiler"],
        "compile_flags": build_info["flags"],
        "binary_sha256": build_info["binary_sha256"],
        "linked_libraries_sha256": build_info["linked_libraries_sha256"],
        "linked_libraries_raw_sha256": build_info["linked_libraries_raw_sha256"],
        "linked_libraries_fingerprint_version": 2,
        "linked_libraries": build_info["linked_libraries"],
        "runner_image_os": build_info["runner_image_os"],
        "runner_image_version": build_info["runner_image_version"],
        "build_packages": build_info["build_packages"],
        "patched_source_sha256": summary["patched_source_sha256"],
        "runtime_source_sha256": summary["runtime_source_sha256"],
        "model_or_estimator_changed": False,
        "declared_analysis_settings_changed": False
    }, indent=2) + "\n")
    (outdir / "sha256_manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-source-dir", required=True, type=Path)
    parser.add_argument("--fdt", required=True, type=Path)
    parser.add_argument("--prep-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--indir", type=Path)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--stage-iterations", type=int, default=400)
    parser.add_argument("--total-iteration-cap", type=int, default=TOTAL_ITERATION_CAP_DEFAULT)
    parser.add_argument("--compiler", default="mpifort")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
