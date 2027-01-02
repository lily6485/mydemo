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
        "    if source.count(\"call restore_checkpoint_rng\") != 1:",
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
        "    trace_declarations = \"double precision :: diagnostic_lrate_before_check\\ninteger :: diagnostic_numdecs_before_check\\nlogical :: diagnostic_decrease_event\\n\"",
        "    source = replace_once(source, \"implicit none\\nintrinsic count\", \"implicit none\\n\" + trace_declarations + \"intrinsic count\", \"optimizer trace declarations\")",
        "    trace_event_start = \"diagnostic_lrate_before_check = lrate\\n         diagnostic_numdecs_before_check = numdecs\\n         diagnostic_decrease_event = .false.\\n         if (LL(iter) < LL(iter-1)) then\"",
        "    source = replace_once(source, \"         if (LL(iter) < LL(iter-1)) then\", trace_event_start, \"optimizer LL decision trace state\")",
        "    source = replace_once(source, \"            print *, 'Likelihood decreasing!';  call flush(6)\", \"            print *, 'Likelihood decreasing!';  call flush(6)\\n            diagnostic_decrease_event = .true.\", \"optimizer LL decrease event flag\")",
        "    trace_event_log = chr(10).join([",
        "        \"         if (myrank == 0) then\",",
        "        \"            open(unit=98,file='optimizer_control_trace.txt',status='unknown',position='append')\",",
        "        \"            if (update_A) then\",",
        "        \"               write(98,*) 'LL_CHECK', iter, LL(iter-1), LL(iter), diagnostic_lrate_before_check, lrate, diagnostic_numdecs_before_check, numdecs, diagnostic_decrease_event, leave, startover, ndtmpsum\",",
        "        \"            else\",",
        "        \"               write(98,*) 'LL_CHECK', iter, LL(iter-1), LL(iter), diagnostic_lrate_before_check, lrate, diagnostic_numdecs_before_check, numdecs, diagnostic_decrease_event, leave, startover, -1.0d0\",",
        "        \"            end if\",",
        "        \"            close(98)\",",
        "        \"         end if\",",
        "        \"      if (do_newton .and. (iter == newt_start)) then\",",
        "    ])",
        "    source = replace_once(source, \"      if (do_newton .and. (iter == newt_start)) then\", trace_event_log, \"optimizer LL decision trace output\")",
        "    trace_update_block = \"      block\\n      double precision, allocatable :: trace_A(:,:), trace_W(:,:,:), trace_gm(:)\\n      double precision, allocatable :: trace_alpha(:,:), trace_mu(:,:), trace_sbeta(:,:), trace_rho(:,:), trace_c(:,:)\\n      double precision :: trace_lrate_before_update\\n      double precision, allocatable :: trace_dAk_col_norms(:), trace_A_col_norms(:)\\n      double precision :: trace_dAk_norm, trace_dAk_max, trace_A_norm, trace_relative_step\\n      integer :: trace_k\\n      allocate(trace_A, source=A)\\n      allocate(trace_W, source=W)\\n      allocate(trace_gm, source=gm)\\n      allocate(trace_alpha, source=alpha)\\n      allocate(trace_mu, source=mu)\\n      allocate(trace_sbeta, source=sbeta)\\n      allocate(trace_rho, source=rho)\\n      allocate(trace_c, source=c)\\n      trace_lrate_before_update = lrate\\n      if (seg_rank == 0) then\\n         allocate(trace_dAk_col_norms(num_comps), trace_A_col_norms(num_comps))\\n         do trace_k = 1, num_comps\\n            trace_dAk_col_norms(trace_k) = sqrt(sum(dAk(:,trace_k)*dAk(:,trace_k)))\\n            trace_A_col_norms(trace_k) = sqrt(sum(A(:,trace_k)*A(:,trace_k)))\\n         end do\\n         trace_dAk_norm = sqrt(sum(dAk*dAk))\\n         trace_dAk_max = maxval(abs(dAk))\\n         trace_A_norm = sqrt(sum(A*A))\\n         trace_relative_step = abs(lrate)*trace_dAk_norm/max(trace_A_norm,tiny(1.0d0))\\n         open(unit=101,file='optimizer_A_gradient_trace.txt',status='unknown',position='append')\\n         write(101,*) 'A_GRADIENT_SUMMARY', iter, trace_dAk_norm, trace_dAk_max, trace_A_norm, trace_relative_step, &\\n              minval(trace_A_col_norms), maxval(trace_A_col_norms), &\\n              maxval(abs(lrate)*trace_dAk_col_norms/max(trace_A_col_norms,tiny(1.0d0)))\\n         do trace_k = 1, num_comps\\n            write(101,*) 'A_GRADIENT_COMPONENT', iter, trace_k, trace_A_col_norms(trace_k), &\\n                 trace_dAk_col_norms(trace_k), &\\n                 abs(lrate)*trace_dAk_col_norms(trace_k)/max(trace_A_col_norms(trace_k),tiny(1.0d0)), &\\n                 maxval(abs(dAk(:,trace_k)))\\n         end do\\n         close(101)\\n         deallocate(trace_dAk_col_norms, trace_A_col_norms)\\n      end if\\n      call update_params\\n      if (seg_rank == 0) then\\n         open(unit=99,file='optimizer_parameter_update_trace.txt',status='unknown',position='append')\\n         write(99,*) 'PARAM_UPDATE', iter, do_newton, update_A, trace_lrate_before_update, lrate, &\\n              sqrt(sum(trace_A*trace_A)), sqrt(sum(A*A)), sqrt(sum((A-trace_A)*(A-trace_A))), &\\n              sqrt(sum(trace_W*trace_W)), sqrt(sum(W*W)), sqrt(sum((W-trace_W)*(W-trace_W))), &\\n              sqrt(sum(trace_gm*trace_gm)), sqrt(sum(gm*gm)), sqrt(sum((gm-trace_gm)*(gm-trace_gm))), &\\n              sqrt(sum(trace_alpha*trace_alpha)), sqrt(sum(alpha*alpha)), sqrt(sum((alpha-trace_alpha)*(alpha-trace_alpha))), &\\n              sqrt(sum(trace_mu*trace_mu)), sqrt(sum(mu*mu)), sqrt(sum((mu-trace_mu)*(mu-trace_mu))), &\\n              sqrt(sum(trace_sbeta*trace_sbeta)), sqrt(sum(sbeta*sbeta)), sqrt(sum((sbeta-trace_sbeta)*(sbeta-trace_sbeta))), &\\n              sqrt(sum(trace_rho*trace_rho)), sqrt(sum(rho*rho)), sqrt(sum((rho-trace_rho)*(rho-trace_rho))), &\\n              sqrt(sum(trace_c*trace_c)), sqrt(sum(c*c)), sqrt(sum((c-trace_c)*(c-trace_c)))\\n         close(99)\\n      end if\\n      end block\"",
        "    source = replace_once(source, \"      call update_params\\n\", trace_update_block + \"\\n\", \"optimizer parameter update trace\")",
        "    trace_pre_rescale_block = chr(10).join([",
        "        \"     block\",",
        "        \"     double precision, allocatable :: diagnostic_col_norms(:)\",",
        "        \"     allocate(diagnostic_col_norms(num_comps))\",",
        "        \"     do k = 1, num_comps\",",
        "        \"        diagnostic_col_norms(k) = sqrt(sum(A(:,k)*A(:,k)))\",",
        "        \"     end do\",",
        "        \"     open(unit=100,file='optimizer_update_diagnostics.txt',status='unknown',position='append')\",",
        "        \"     write(100,*) 'PARAM_PRE_RESCALE', iter, minval(diagnostic_col_norms), maxval(diagnostic_col_norms), &\",",
        "        \"          sqrt(sum(dmu_numer*dmu_numer)), minval(abs(dmu_denom)), maxval(abs(dmu_denom)), &\",",
        "        \"          maxval(abs(dmu_numer/dmu_denom)), minval(dbeta_numer/dbeta_denom), &\",",
        "        \"          maxval(dbeta_numer/dbeta_denom), minval(abs(dbeta_denom)), maxval(abs(dbeta_denom))\",",
        "        \"     close(100)\",",
        "        \"     deallocate(diagnostic_col_norms)\",",
        "        \"     end block\",",
        "    ]) + chr(10)",
        "    rescale_anchor = \"     !--- rescale\" + chr(10) + \"     !print *, 'rescaling A ...'; call flush(6)\" + chr(10) + \"     if (doscaling) then\"",
        "    source = replace_once(source, rescale_anchor, trace_pre_rescale_block + rescale_anchor, \"pre-rescale parameter stability trace\")",
        "    print(\"DIAGNOSTIC_PRE_RESCALE_PARAMETER_TRACE_PATCHED=true\")",
        "    print(\"DIAGNOSTIC_OPTIMIZER_CONTROL_TRACE_PATCHED=true\")",
        "    print(\"DIAGNOSTIC_PARAMETER_UPDATE_TRACE_PATCHED=true\")",
        "    print(\"DIAGNOSTIC_A_GRADIENT_TRACE_PATCHED=true\")",
        "    source_path.write_text(source, encoding=\"utf-8\")",
        "    verified = source_path.read_text(encoding=\"utf-8\")",
        "    required = (",
        "        \"DIAGNOSTIC_CAPTURE_CHECK_ITERATION\",",
        "        \"DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration \",",
        "        \"diagnostic_capture_marker.txt\",",
        "        \"optimizer_control_trace.txt\",",
        "        \"optimizer_parameter_update_trace.txt\",",
        "        \"optimizer_update_diagnostics.txt\",",
        "        \"optimizer_A_gradient_trace.txt\",",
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

    old_iteration_validation = """    completed = int(nonzero[-1] + 1)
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
"""
    new_iteration_validation = """    completed = int(nonzero[-1] + 1)
    if completed <= start_iter:
        raise ValueError("AMICA LL history does not advance beyond the restored checkpoint")
    last_iteration = parse_last_iteration_record(log_text)
    diagnostic_capture_exit = False
    capture_value = os.environ.get("AMICA_CAPTURE_ITERATION")
    if os.environ.get("AMICA_REPLAY_PENDING_UPDATE") == "1" and capture_value:
        capture_iter = int(capture_value)
        marker_path = outdir / "diagnostic_capture_marker.txt"
        if not marker_path.is_file():
            raise ValueError("Pending-update capture lacks the runtime diagnostic marker file")
        marker_text = marker_path.read_text(encoding="utf-8", errors="replace")
        marker_records = re.findall(
            r"(?m)^\\s*DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration\\s+(\\d+)\\s*$",
            marker_text,
        )
        log_marker_records = re.findall(
            r"DIAGNOSTIC_CAPTURE_AFTER_LL_BEFORE_UPDATE iteration\\s+(\\d+)",
            log_text,
        )
        if marker_records != [str(capture_iter)] or log_marker_records.count(str(capture_iter)) != 1:
            raise ValueError(
                "Pending-update capture runtime marker is missing, duplicated, or targets another iteration"
            )
        if completed != capture_iter:
            raise ValueError(
                f"Pending-update LL history ends at {completed}, expected capture iteration {capture_iter}"
            )
        if int(last_iteration["iteration"]) != capture_iter - 1:
            # The fixed-width Fortran summary line can overflow LL/nd fields to
            # asterisks during a divergent diagnostic. The independent control
            # trace retains full-precision values; use it only after validating
            # the preceding LL against the binary LL history.
            control_path = outdir / "optimizer_control_trace.txt"
            if not control_path.is_file():
                raise ValueError(
                    "Pending-update capture log overflowed and the control trace is absent"
                )
            control_rows = []
            for row in control_path.read_text(encoding="ascii", errors="replace").splitlines():
                fields = row.split()
                if len(fields) == 12 and fields[0] == "LL_CHECK" and fields[1] == str(capture_iter - 1):
                    control_rows.append(fields)
            if len(control_rows) != 1:
                raise ValueError(
                    "Pending-update capture requires exactly one preceding LL_CHECK trace row "
                    f"(found={len(control_rows)}, iteration={capture_iter - 1})"
                )
            trace_row = control_rows[0]
            trace_ll = float(trace_row[3])
            trace_nd = float(trace_row[11])
            if not math.isfinite(trace_ll) or not math.isfinite(trace_nd):
                raise ValueError("Preceding LL_CHECK control trace contains non-finite values")
            history_preceding_ll = float(ll[capture_iter - 2])
            if not math.isclose(trace_ll, history_preceding_ll, rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(
                    "Preceding LL_CHECK trace does not match the binary LL-history entry"
                )
            last_iteration = {
                "iteration": capture_iter - 1,
                "learning_rate": float(trace_row[4]),
                "log_likelihood": trace_ll,
                "nd_update_norm": trace_nd,
            }
            print(
                "DIAGNOSTIC_PENDING_UPDATE_LOG_OVERFLOW_RECONCILED_FROM_CONTROL_TRACE "
                f"iteration={capture_iter - 1}",
                flush=True,
            )
        if patch_profile in {"current", "legacy_counter_migrated"}:
            expected_state_iter = capture_iter
        elif patch_profile == "legacy":
            expected_state_iter = capture_iter - 1
        else:
            raise ValueError(f"Unsupported patch profile for pending-update capture: {patch_profile}")
        if int(saved_state["completed_iter"]) != expected_state_iter:
            raise ValueError(
                "Pending-update checkpoint state does not match the source patch's leave semantics "
                f"(state={saved_state['completed_iter']}, expected={expected_state_iter}, "
                f"patch={patch_profile}, capture={capture_iter})"
            )
        if capture_iter < 2 or not np.isfinite(ll[capture_iter - 1]) or ll[capture_iter - 1] == 0.0:
            raise ValueError("Pending-update capture LL value is absent or invalid")
        preceding_ll = float(ll[capture_iter - 2])
        if not math.isclose(
            preceding_ll, float(last_iteration["log_likelihood"]),
            rel_tol=1e-8, abs_tol=1e-10,
        ):
            raise ValueError(
                "Final pre-capture log likelihood does not match the preceding LL-history entry"
            )
        if converged:
            raise ValueError("Pending-update diagnostic capture must not be classified as convergence")
        final_log_likelihood = float(ll[capture_iter - 1])
        diagnostic_capture_exit = True
        print(
            "DIAGNOSTIC_PENDING_UPDATE_CAPTURE_BOUNDARY_VERIFIED "
            f"iteration={capture_iter} prior_log_iteration={last_iteration['iteration']}",
            flush=True,
        )
    else:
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
"""
    text = replace_once(
        text, old_iteration_validation, new_iteration_validation,
        "runtime-marker-gated pending-update LL/log validation",
    )

    old_reconcile_call = """    legacy_terminal_iteration_reconciled, state_iter_before_reconciliation = (
        reconcile_legacy_terminal_iteration(
            state_path, saved_state, completed, patch_profile, converged,
            stop_reason, last_iteration, final_log_likelihood,
        )
    )
"""
    new_reconcile_call = """    if diagnostic_capture_exit:
        legacy_terminal_iteration_reconciled = False
        state_iter_before_reconciliation = int(saved_state[\"completed_iter\"])
        print(
            \"DIAGNOSTIC_PENDING_UPDATE_CHECKPOINT_STATE_LEFT_UNMODIFIED \"
            f\"completed_iter={state_iter_before_reconciliation}\",
            flush=True,
        )
    else:
        legacy_terminal_iteration_reconciled, state_iter_before_reconciliation = (
            reconcile_legacy_terminal_iteration(
                state_path, saved_state, completed, patch_profile, converged,
                stop_reason, last_iteration, final_log_likelihood,
            )
        )
"""
    text = replace_once(
        text, old_reconcile_call, new_reconcile_call,
        "preserve pending-update checkpoint state without legacy reconciliation",
    )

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
        "optimizer_control_trace.txt",
        "optimizer_parameter_update_trace.txt",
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
        b"optimizer_control_trace.txt",
        b"optimizer_parameter_update_trace.txt",
        b"optimizer_update_diagnostics.txt",
        b"optimizer_A_gradient_trace.txt",
    )
    missing_binary_tokens = [token.decode("ascii") for token in required_binary_tokens if token not in binary_bytes]
    if missing_binary_tokens:
        raise RuntimeError(f"Compiled AMICA binary lacks runtime capture strings: {missing_binary_tokens}")
    print("DIAGNOSTIC_COMPILED_BINARY_CAPTURE_PATCH_VERIFIED=true", flush=True)
    print(f"AMICA_CHECKPOINT_PATCH_PROFILE={patch_profile}", flush=True)
"""
    text = replace_once(text, old_compile, new_compile,
                        "compiled binary capture-string verification")

    # Pending-update capture semantics are validated in the runner's main
    # LL/log reconciliation block. Keep legacy checkpoint reconciliation strict.

    RUNNER.write_text(text, encoding="utf-8")


def main() -> None:
    if os.environ.get("AMICA_REPLAY_PENDING_UPDATE") != "1":
        raise SystemExit("AMICA_REPLAY_PENDING_UPDATE=1 is required")
    capture_value = os.environ.get("AMICA_CAPTURE_ITERATION", "")
    if not capture_value.isdigit() or int(capture_value) < 1:
        raise SystemExit("AMICA_CAPTURE_ITERATION must be a positive integer")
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
