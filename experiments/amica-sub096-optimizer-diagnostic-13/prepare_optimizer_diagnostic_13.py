#!/usr/bin/env python3
"""Prepare the isolated 13-series AMICA diagnostic runner.

This is execution plumbing only. It replays the pending update from the
iteration-1358 pre-update checkpoint, exposes two single-factor switches, and
stops after evaluating iteration 1362. It does not alter estimator equations.
"""
from __future__ import annotations

import os
import py_compile
from pathlib import Path

ROOT = Path(os.environ.get("GITHUB_WORKSPACE", Path(__file__).resolve().parents[2]))
HELPER = ROOT / "checkpoint-tooling" / "scripts" / "patch_amica_checkpoint_support.py"
RUNNER = ROOT / "checkpoint-tooling" / "scripts" / "run_amica_optimizer_checkpoint_stage.py"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected exactly one anchor, found {n}")
    return text.replace(old, new, 1)


def patch_helper() -> None:
    text = HELPER.read_text(encoding="utf-8")
    if "import os\n" not in text:
        text = replace_once(text, "import argparse\n", "import argparse\nimport os\n", "helper os import")
    start = text.index("def patch_rng_restore_at_optimizer_boundary(")
    end = text.index("\ndef patch_source(", start)
    function = chr(10).join([
        "def patch_rng_restore_at_optimizer_boundary(source_dir: Path) -> None:",
        "    \"\"\"Restore the saved RNG and capture the requested likelihood before update.\"\"\"",
        "    source_path = source_dir / \"amica17.f90\"",
        "    source = source_path.read_text(encoding=\"utf-8\")",
        "    source = replace_once(source, \"iter = resume_iter + 1\", \"iter = resume_iter\",",
        "                          \"re-evaluate checkpoint boundary likelihood and apply its pending update\")",
        "    source = replace_once(source, \"         if (use_grad_norm) then\\n             if (ndtmpsum .le. min_nd) then\",",
        "                          \"         if (use_grad_norm .and. update_A) then\\n             if (ndtmpsum .le. min_nd) then\",",
        "                          \"avoid false convergence when A is frozen; ndtmpsum is only computed when update_A is enabled\")",
        "    source = replace_once(source, \"if ((lrate .le. minlrate) .or. (ndtmpsum .le. min_nd)) then\",",
        "                          \"if ((lrate .le. minlrate) .or. (update_A .and. (ndtmpsum .le. min_nd))) then\",",
        "                          \"do not use the A-gradient norm as a stop condition when A is frozen\")",
        "    print(\"DIAGNOSTIC_A_FROZEN_GRAD_NORM_GUARD_PATCHED=true\")",
        "    print(\"DIAGNOSTIC_A_FROZEN_DECREASE_GUARD_PATCHED=true\")",
        "    if source.count(\"call restore_checkpoint_rng\") != 1:"
        "        raise ValueError(\"Source is already runtime-patched or lacks the original RNG restore call\")",
        "    anchor = chr(10).join([",
        "        \"!XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX main loop XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX\",",
        "        \"if (segment_end_iter <= 0) segment_end_iter = max_iter\",",
        "    ]) + chr(10)",
        "    addition = (",
        "        \"if (resume_iter > 0) then\" + chr(10)",
        "        + \"   if (myrank == 0) call restore_checkpoint_rng\" + chr(10)",
        "        + \"   call MPI_BARRIER(MPI_COMM_WORLD, ierr)\" + chr(10)",
        "        + \"end if\" + chr(10) + chr(10) + anchor",
        "    )",
        "    source = replace_once(source, anchor, addition, \"final pre-optimizer RNG restore boundary\")",
        "",
        "    capture = os.environ.get(\"AMICA_CAPTURE_ITERATION\")",
        "    if capture:",
        "        capture_iter = int(capture)",
        "        if capture_iter < 1:",
        "            raise ValueError(\"AMICA_CAPTURE_ITERATION must be positive\")",
        "        capture_anchor = \"   call MPI_BCAST(leave,1,MPI_LOGICAL,0,seg_comm,ierr)\" + chr(10)",
        "        capture_code = (",
        "            \"   if (seg_rank == 0) then\" + chr(10)",
        "            + \"      if (myrank == 0) print *, 'DIAGNOSTIC_CAPTURE_CHECK_ITERATION ', iter\" + chr(10)",
        
        "            + f\"      if (iter == {capture_iter}) then\" + chr(10)",
        "            + \"         leave = .true.\" + chr(10)",
        "            + \"         if (myrank == 0) then\" + chr(10)",
        "            + \"            print *, 'DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration ', iter\" + chr(10)",
        "            + \"            write(20,*) 'DIAGNOSTIC_CAPTURE_CHECK_ITERATION ', iter\" + chr(10)",
        "            + \"            write(20,*) 'DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration ', iter\" + chr(10)",
        "            + \"            open(unit=97,file='diagnostic_capture_marker.txt',status='replace',action='write')\" + chr(10)",
        "            + \"            write(97,*) 'DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration ', iter\" + chr(10)",
        "            + \"            close(97)\" + chr(10)",
        "            + \"            call flush(6)\" + chr(10)",
        "            + \"            call flush(20)\" + chr(10)",
        "            + \"         end if\" + chr(10)",
        "            + \"      end if\" + chr(10)",
        "            + \"   end if\" + chr(10) + capture_anchor",
        "        )",
        "        source = replace_once(source, capture_anchor, capture_code,",
        "                              \"diagnostic capture after likelihood and before parameter update\")",
        "    source_path.write_text(source, encoding=\"utf-8\")",
        "    verified = source_path.read_text(encoding=\"utf-8\")",
        "    required = (",
        "        \"DIAGNOSTIC_CAPTURE_CHECK_ITERATION\",",
        "        \"DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration \",",
        "        \"diagnostic_capture_marker.txt\",",
        "        f\"if (iter == {capture_iter}) then\",",
        "    )",
        "    missing = [token for token in required if token not in verified]",
        "    if missing:",
        "        raise RuntimeError(f\"Runtime capture patch did not persist in amica17.f90: {missing}\")"
    ]) + chr(10)
    text = text[:start] + function + text[end:]
    HELPER.write_text(text, encoding="utf-8")


def patch_runner() -> None:
    text = RUNNER.read_text(encoding="utf-8")
    text = replace_once(
        text, '"rholratefact 0.500000", "do_newton 1", "newt_start 50", "newt_ramp 10",',
        '"rholratefact 0.500000", f"do_newton {int(os.environ.get(\'AMICA_DO_NEWTON\', \'1\'))}", "newt_start 50", "newt_ramp 10",',
        "Newton switch in input.param",
    )
    text = replace_once(
        text, '"decwindow 1", "max_decs 3", "fix_init 0", "update_A 1", "update_c 1",',
        '"decwindow 1", "max_decs 3", "fix_init 0", f"update_A {int(os.environ.get(\'AMICA_UPDATE_A\', \'1\'))}", "update_c 1",',
        "A update switch in input.param",
    )
    old_binary = """        elif previous_summary.get("optimizer_binary_sha256") != build_info["binary_sha256"]:
            raise ValueError("Exact checkpoint binary SHA-256 differs from this public build")
"""
    new_binary = """        elif previous_summary.get("optimizer_binary_sha256") != build_info["binary_sha256"]:
            if os.environ.get("AMICA_REPLAY_PENDING_UPDATE") != "1":
                raise ValueError("Exact checkpoint binary SHA-256 differs from this public build")
            print("DIAGNOSTIC_PENDING_UPDATE_BINARY_DIFF_ALLOWED=true", flush=True)
"""
    text = replace_once(text, old_binary, new_binary, "diagnostic-only binary fingerprint allowance")

    old_source_guard = """        if previous_summary.get("patched_source_sha256") != patched_source_hashes:
            raise ValueError("Exact checkpoint patched source fingerprint differs from this build")
"""
    new_source_guard = """        if previous_summary.get("patched_source_sha256") != patched_source_hashes:
            if os.environ.get("AMICA_REPLAY_PENDING_UPDATE") != "1":
                raise ValueError("Exact checkpoint patched source fingerprint differs from this public build")
            previous_sources = previous_summary.get("patched_source_sha256")
            if not isinstance(previous_sources, dict) or set(previous_sources) != set(patched_source_hashes):
                raise ValueError("Diagnostic source fingerprint key set differs from immutable checkpoint")
            changed_sources = sorted(
                name for name in patched_source_hashes
                if previous_sources[name] != patched_source_hashes[name]
            )
            if changed_sources != ["amica17.f90"]:
                raise ValueError(f"Unexpected diagnostic source fingerprint changes: {changed_sources}")
            print("DIAGNOSTIC_ONLY_MAIN_LOOP_RESUME_COORDINATE_PATCH_ALLOWED=true", flush=True)
"""
    text = replace_once(text, old_source_guard, new_source_guard,
                        "diagnostic-only main loop source fingerprint allowance")

    old_capture_call = """    patch_rng_restore_at_optimizer_boundary(patched_source)
    terminal_iteration_checkpoint_fix_applied = patch_profile == "legacy_counter_migrated"
"""
    new_capture_call = """    patch_rng_restore_at_optimizer_boundary(patched_source)
    capture_iter = os.environ.get("AMICA_CAPTURE_ITERATION")
    runtime_text = (patched_source / "amica17.f90").read_text(encoding="utf-8")
    required_capture_tokens = (
        "DIAGNOSTIC_CAPTURE_CHECK_ITERATION",
        "DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration ",
        "diagnostic_capture_marker.txt",
        f"if (iter == {capture_iter}) then",
    )
    missing_capture_tokens = [token for token in required_capture_tokens if token not in runtime_text]
    if missing_capture_tokens:
        raise RuntimeError(f"AMICA runtime source lacks capture patch: {missing_capture_tokens}")
    if sha256(patched_source / "amica17.f90") == patched_source_hashes.get("amica17.f90"):
        raise RuntimeError("AMICA capture patch did not change the compiled Fortran source fingerprint")
    print("DIAGNOSTIC_RUNTIME_SOURCE_CAPTURE_PATCH_VERIFIED=true", flush=True)
    terminal_iteration_checkpoint_fix_applied = patch_profile == "legacy_counter_migrated"
"""
    text = replace_once(text, old_capture_call, new_capture_call,
                        "runtime capture source and fingerprint verification")

    old_compile = """    build_info = compile_checkpoint_binary(patched_source, binary, args.compiler, env)
    print(f"AMICA_CHECKPOINT_PATCH_PROFILE={patch_profile}", flush=True)
"""
    new_compile = """    build_info = compile_checkpoint_binary(patched_source, binary, args.compiler, env)
    binary_bytes = binary.read_bytes()
    required_binary_tokens = (
        b"DIAGNOSTIC_CAPTURE_CHECK_ITERATION",
        b"DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration ",
        b"diagnostic_capture_marker.txt",
    )
    missing_binary_tokens = [token.decode("ascii") for token in required_binary_tokens if token not in binary_bytes]
    if missing_binary_tokens:
        raise RuntimeError(f"Compiled AMICA binary lacks runtime capture strings: {missing_binary_tokens}")
    print("DIAGNOSTIC_COMPILED_BINARY_CAPTURE_PATCH_VERIFIED=true", flush=True)
    print(f"AMICA_CHECKPOINT_PATCH_PROFILE={patch_profile}", flush=True)
"""
    text = replace_once(text, old_compile, new_compile,
                        "compiled binary capture-string verification")

    old_guard = """    if not legacy_convergence_exit:
        raise ValueError(
"""
    new_guard = """    diagnostic_capture_exit = (
        patch_profile == "legacy"
        and os.environ.get("AMICA_CAPTURE_ITERATION") == str(completed)
        and not converged
        and stop_reason == "max_iter_or_unknown_exit"
        and saved_completed == completed - 1
        and int(last_iteration["iteration"]) == completed
        and math.isclose(
            float(last_iteration["log_likelihood"]),
            final_log_likelihood,
            rel_tol=1e-8,
            abs_tol=1e-10,
        )
    )
    if not (legacy_convergence_exit or diagnostic_capture_exit):
        raise ValueError(
"""
    text = replace_once(text, old_guard, new_guard, "diagnostic capture checkpoint reconciliation")

    RUNNER.write_text(text, encoding="utf-8")


def main() -> None:
    if os.environ.get("AMICA_REPLAY_PENDING_UPDATE") != "1":
        raise SystemExit("AMICA_REPLAY_PENDING_UPDATE=1 is required")
    if os.environ.get("AMICA_CAPTURE_ITERATION") != "1362":
        raise SystemExit("AMICA_CAPTURE_ITERATION must be 1362")
    for name, value in (("AMICA_DO_NEWTON", os.environ.get("AMICA_DO_NEWTON", "1")),
                        ("AMICA_UPDATE_A", os.environ.get("AMICA_UPDATE_A", "1"))):
        if value not in {"0", "1"}:
            raise SystemExit(f"{name} must be 0 or 1")
    patch_helper()
    patch_runner()
    py_compile.compile(str(HELPER), doraise=True)
    py_compile.compile(str(RUNNER), doraise=True)
    print("DIAGNOSTIC_PATCH_PYTHON_SYNTAX_VERIFIED=true")
    print("RESUME_AT_ITERATION_1358_TO_REPLAY_PENDING_UPDATE=true")
    print("CAPTURE_AFTER_LL_1362_BEFORE_UPDATE=true")
    print("ESTIMATOR_EQUATIONS_CHANGED=false")


if __name__ == "__main__":
    main()
