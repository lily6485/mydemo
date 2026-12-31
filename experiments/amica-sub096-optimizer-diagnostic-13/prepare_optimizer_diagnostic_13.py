#!/usr/bin/env python3
"""Prepare the isolated 13-series AMICA diagnostic runner.

This is execution plumbing only. It replays the pending update from the
iteration-1358 pre-update checkpoint, exposes two single-factor switches, and
stops after evaluating iteration 1362. It does not alter estimator equations.
"""
from __future__ import annotations

import os
import py_compile
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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
    function = """def patch_rng_restore_at_optimizer_boundary(source_dir: Path) -> None:
    \"\"\"Restore RNG, replay the pending 1358 update, and add a diagnostic stop.\"\"\"
    source_path = source_dir / "amica17.f90"
    source = source_path.read_text(encoding="utf-8")
    if source.count("call restore_checkpoint_rng") != 1:
        raise ValueError("Source is already runtime-patched or lacks the original RNG restore call")
    anchor = \"\"\"!XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX main loop XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if (segment_end_iter <= 0) segment_end_iter = max_iter
\"\"\"
    addition = \"\"\"if (resume_iter > 0) then
   if (myrank == 0) call restore_checkpoint_rng
   call MPI_BARRIER(MPI_COMM_WORLD, ierr)
end if

\"\"\" + anchor
    source = replace_once(source, anchor, addition, "final pre-optimizer RNG restore boundary")

    if os.environ.get("AMICA_REPLAY_PENDING_UPDATE") == "1":
        pending_anchor = "call system_clock(c1)\\ndo\\n"
        pending_update = (
            "call system_clock(c1)\\n"
            "if (resume_iter > 0) then\\n"
            "   iter = resume_iter\\n"
            "   call get_updates_and_likelihood\\n"
            "   call accum_updates_and_likelihood\\n"
            "   call update_params\\n"
            "   last_completed_iter = resume_iter\\n"
            "   iter = resume_iter + 1\\n"
            "end if\\n"
            "do\\n"
        )
        source = replace_once(source, pending_anchor, pending_update,
                              "replay pending pre-update checkpoint iteration")

    capture = os.environ.get("AMICA_CAPTURE_ITERATION")
    if capture:
        capture_iter = int(capture)
        if capture_iter < 1:
            raise ValueError("AMICA_CAPTURE_ITERATION must be positive")
        capture_anchor = "   call MPI_BCAST(leave,1,MPI_LOGICAL,0,seg_comm,ierr)\\n"
        capture_code = (
            f"   if (myrank == 0 .and. iter == {capture_iter}) then\\n"
            "      leave = .true.\\n"
            "      print *, 'DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration ', iter\\n"
            "      call flush(6)\\n"
            "   end if\\n"
        ) + capture_anchor
        source = replace_once(source, capture_anchor, capture_code,
                              "diagnostic capture after likelihood and before parameter update")
    source_path.write_text(source, encoding="utf-8")


def patch_runner() -> None:
    text = RUNNER.read_text(encoding="utf-8")
    text = replace_once(
        text, '"rholratefact 0.500000", "do_newton 1", "newt_start 50", "newt_ramp 10",',
        '"rholratefact 0.500000", f"do_newton {int(os.environ.get(\'AMICA_DO_NEWTON\', \'1\'))}", "newt_start 50", "newt_ramp 10",',
        "Newton switch in input.param",
    )
    text = replace_once(
        text, '"newtrate 1.000000", "do_reject 0", "numrej 10", "rejsig 3.000000",',
        '"newtrate 1.000000", "do_reject 0", "numrej 10", "rejsig 3.000000",',
        "stable parameter row",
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
    print("PENDING_ITERATION_1358_UPDATE_REPLAY_ENABLED=true")
    print("CAPTURE_AFTER_LL_1362_BEFORE_UPDATE=true")
    print("ESTIMATOR_EQUATIONS_CHANGED=false")


if __name__ == "__main__":
    main()
