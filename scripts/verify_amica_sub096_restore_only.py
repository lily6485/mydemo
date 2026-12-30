#!/usr/bin/env python3
"""Run AMICA's full checkpoint restore path and exit before any optimizer iteration."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.patch_amica_checkpoint_support import apply_patch
from scripts.run_amica_binary_stage import parse_log
from scripts.run_amica_optimizer_checkpoint_stage import (
    AMICA_COMMIT,
    DATASET_COMMIT,
    build_input_param,
    choose_checkpoint_patch_profile,
    compile_checkpoint_binary,
    migrate_legacy_likelihood_checkpoint,
    parse_checkpoint_state,
    patch_initial_random_seed,
    prepare_patched_source_profiles,
    write_gnu_vector_math_compat,
    sha256,
    validate_legacy_checkpoint_build_environment,
    validate_prepared_input,
    validate_previous_checkpoint,
    validate_resume_restore_log,
)

PROTECTED = (
    "A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta",
    "rho", "LL", "comp_list", "checkpoint_rng_state.txt",
)


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix().encode()
        h.update(len(rel).to_bytes(8, "little"))
        h.update(rel)
        h.update(bytes.fromhex(sha256(path)))
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-source-dir", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--run-log", type=Path, required=True)
    p.add_argument("--fdt", type=Path, required=True)
    p.add_argument("--prep-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--compiler", default="mpifort")
    args = p.parse_args()

    upstream = args.upstream_source_dir.resolve()
    original_checkout = args.checkpoint_dir.resolve()
    run_log = args.run_log.resolve()
    fdt = args.fdt.resolve()
    out = args.output_dir.resolve()
    prep = json.loads(args.prep_json.read_text(encoding="utf-8"))
    info = validate_prepared_input(prep, fdt)
    require(prep["amica_input_sha256"] == "c6520e4f0cbb35eb787395fde0738f994bd8b15924c4450375b4ac02001ee973",
            "Rebuilt FDT does not match the archived sub-096 input hash")
    require(subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                           check=True, capture_output=True, text=True).stdout.strip() == AMICA_COMMIT,
            "Upstream AMICA commit is not the pinned revision")
    require(not out.exists() or not any(out.iterdir()), "Restore-only output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    build = out / "build"
    build.mkdir()
    require(run_log.is_file() and sha256(run_log) == "ee03936ba16abea4627e5d81ab5347885c81bc5a4f01e91982155a6eab13ddeb",
            "Archived AMICA run log does not match the checkpoint manifest")
    original_digest = tree_digest(original_checkout)
    staged = out / "staged-checkpoint"
    shutil.copytree(original_checkout, staged)
    shutil.copy2(run_log, staged / "amica_run.log")
    manifest = json.loads((staged / "sha256_manifest.json").read_text())
    for name, digest in manifest.items():
        require((staged / name).is_file() and sha256(staged / name) == digest,
                f"Staged checkpoint manifest mismatch: {name}")
    original = staged

    original_summary = json.loads((original / "amica_stage_summary.json").read_text())
    require(original_summary.get("participant_id") == "sub-096", "Wrong participant checkpoint")
    require(original_summary.get("checkpoint_patch_profile") == "legacy", "Expected original legacy checkpoint")
    require(original_summary.get("legacy_terminal_iteration_reconciled") is True,
            "Legacy terminal iteration reconciliation provenance is missing")
    require(original_summary.get("convergence_criteria_met") is True,
            "Expected the archived false-positive legacy stop before migration")

    profiles, profile_hashes = prepare_patched_source_profiles(upstream, build, int(original_summary["random_seed"]))
    selected = choose_checkpoint_patch_profile(original_summary["patched_source_sha256"], profile_hashes)
    require(selected == "legacy", f"Expected legacy source profile, got {selected}")
    migrated = out / "migrated-checkpoint"
    migration_audit = migrate_legacy_likelihood_checkpoint(
        original, migrated,
        participant_id="sub-096",
        input_sha=prep["amica_input_sha256"],
        total_cap=int(original_summary["total_iteration_cap"]),
        legacy_source_hashes=profile_hashes["legacy"],
        migrated_source_hashes=profile_hashes["legacy_counter_migrated"],
    )
    n_components, state = validate_previous_checkpoint(
        migrated, "sub-096", prep["amica_input_sha256"],
        int(original_summary["total_iteration_cap"]), info["n_channels"],
    )
    start_iter = int(state["completed_iter"])
    require(start_iter == 1368, f"Unexpected checkpoint iteration {start_iter}")
    require(int(state["numincs"]) == 0, "Migrated numincs must be zero")
    require(int(original_summary["threads"]) == args.threads,
            "Thread count differs from the original checkpoint")
    require(int(original_summary["random_seed"]) == 28387861,
            "Participant random seed differs from the archived checkpoint")

    # Rebuild the migrated profile plus one narrowly-scoped test-only loop guard.
    restore_source = build / "restore-only-source"
    apply_patch(
        upstream, restore_source,
        terminal_iteration_checkpoint_fix=False,
        likelihood_counter_fix=True,
        restore_only=True,
    )
    patch_initial_random_seed(restore_source, int(original_summary["random_seed"]))
    write_gnu_vector_math_compat(restore_source)
    base_source = profiles["legacy_counter_migrated"]
    restore_main = (restore_source / "amica17.f90").read_text()
    guard = """   if (restore_only == 1) then
      if (myrank == 0) then
         print *, 'RESTORE_ONLY_ZERO_ITERATIONS'; call flush(6)
      end if
      exit
   end if
"""
    require(restore_main.count(guard) == 1, "Restore-only guard is missing or duplicated")
    restore_main = restore_main.replace(guard, "", 1)
    final_rng_reset = """if (restore_only == 1) then
   if (resume_iter > 0 .and. myrank == 0) call restore_checkpoint_rng
   call MPI_BARRIER(MPI_COMM_WORLD, ierr)
end if
"""
    parser_addition = """     case('restore_only')
        read(tmparg,'(i12)') restore_only
        print *, 'restore_only = ', restore_only; call flush(6)
"""
    broadcast_addition = "call MPI_BCAST(restore_only,1,MPI_INTEGER,0,seg_comm,ierr)\n"
    for extra, label in ((final_rng_reset, "final RNG reset"), (parser_addition, "parser control"), (broadcast_addition, "MPI control")):
        require(restore_main.count(extra) == 1, f"Restore-only {label} is missing or duplicated")
        restore_main = restore_main.replace(extra, "", 1)
    require(restore_main == (base_source / "amica17.f90").read_text(),
            "Restore-only main-source diff exceeds the declared control additions")
    restore_header = (restore_source / "amica17_header.f90").read_text()
    base_header = (base_source / "amica17_header.f90").read_text()
    require(restore_header.replace(", restore_only = 0", "", 1) == base_header,
            "Restore-only header diff exceeds the single control variable")
    for name in ("funmod2.f90", "vrda_gnu_compat.f90"):
        require(sha256(restore_source / name) == sha256(base_source / name),
                f"Unexpected restore-only change in {name}")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["OMP_DYNAMIC"] = "FALSE"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    binary = build / "amica17-restore-only"
    build_info = compile_checkpoint_binary(restore_source, binary, args.compiler, env)
    validate_legacy_checkpoint_build_environment(build_info)
    require(build_info["compiler_version"] == original_summary["compiler_version"],
            "Compiler version differs from the archived checkpoint")
    require(build_info["linked_libraries_sha256"] == original_summary["linked_libraries_sha256"],
            "Linked-library fingerprint differs from the archived checkpoint")
    require(build_info["build_packages"] == original_summary["build_packages"],
            "Build package versions differ from the archived checkpoint")
    require(build_info["runner_image_os"] == original_summary["runner_image_os"] and
            build_info["runner_image_version"] == original_summary["runner_image_version"],
            "Runner image differs from the archived checkpoint")

    param_text = build_input_param(
        fdt=fdt, outdir=out, indir=migrated,
        n_channels=info["n_channels"], n_samples=info["n_samples"],
        threads=args.threads, total_cap=int(original_summary["total_iteration_cap"]),
        start_iter=start_iter, end_iter=start_iter + 1,
        n_components=n_components, state=state,
    ) + "restore_only 1\n"
    param = out / "input.param"
    param.write_text(param_text, encoding="ascii")
    log_path = out / "amica_run.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            ["mpirun", "--bind-to", "none", "-np", "1", str(binary), str(param)],
            cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
    require(proc.returncode == 0, f"Restore-only AMICA process failed ({proc.returncode})")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    validate_resume_restore_log(log_text, start_iter)
    require("RESTORE_ONLY_ZERO_ITERATIONS" in log_text,
            "Fortran did not confirm the zero-iteration exit")
    require(not re.search(r"^\s*iter\s+\d+\s+lrate\s*=", log_text, re.M),
            "An optimizer iteration record was emitted; refusing this run")
    _, _, _, load_checks = parse_log(log_text)
    expected_loads = ("A", "c", "gm", "alpha", "mu", "sbeta", "rho", "mean", "S_loaded")
    missing_loads = [name for name in expected_loads if not load_checks.get(name)]
    require(not missing_loads, f"Checkpoint load markers missing: {missing_loads}; AMICA log tail:\n{log_text[-6000:]}")

    for name in PROTECTED:
        src, dst = migrated / name, out / name
        require(src.is_file() and dst.is_file(), f"Missing restored state file {name}")
        require(sha256(src) == sha256(dst), f"Restored bytes differ for {name}")
    migrated_state = parse_checkpoint_state(migrated / "checkpoint_state.txt")
    restored_state = parse_checkpoint_state(out / "checkpoint_state.txt")
    require(migrated_state == restored_state, "Optimizer scalar state changed during restore-only serialization")
    require(int(restored_state["completed_iter"]) == start_iter,
            "Restore-only serialization changed completed_iter")
    require(int(restored_state["numincs"]) == 0, "Restored migrated counter is not zero")
    require(tree_digest(original_checkout) == original_digest,
            "Original checkpoint tree changed during restore-only validation")

    report = {
        "status": "pass",
        "participant_id": "sub-096",
        "checkpoint_iteration": start_iter,
        "optimizer_iterations_executed": 0,
        "restore_only_marker_seen": True,
        "optimizer_iteration_log_records": 0,
        "fdt_sha256": prep["amica_input_sha256"],
        "fdt_bytes": fdt.stat().st_size,
        "migration_audit": migration_audit,
        "original_checkpoint_unchanged": True,
        "archived_run_log_sha256": sha256(run_log),
        "model_and_history_files_byte_identical": list(PROTECTED),
        "optimizer_state_fields_identical": True,
        "rng_state_byte_identical": True,
        "component_mapping_byte_identical": True,
        "build_environment_matched": True,
        "test_only_source_diff": [
            "amica17.f90: restore_only parameter parser, MPI broadcast, final pre-loop RNG reapplication, and zero-iteration guard",
            "amica17_header.f90: one restore_only control variable",
        ],
        "amica_binary_executed": True,
        "optimizer_update_executed": False,
        "component_review_packet_created": False,
        "connectivity_analysis_performed": False,
    }
    (out / "restore_only_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"RESTORE_ONLY_VERIFICATION_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
