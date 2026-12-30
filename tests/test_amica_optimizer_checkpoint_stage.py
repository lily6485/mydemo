from __future__ import annotations

import json
from pathlib import Path

import pytest
import numpy as np

from scripts.patch_amica_checkpoint_support import (
    patch_likelihood_increment_counter,
    patch_rng_restore_at_optimizer_boundary,
    patch_leave_iteration,
)
from scripts.run_amica_optimizer_checkpoint_stage import (
    AMICA_COMMIT,
    DATASET_COMMIT,
    TOTAL_ITERATION_CAP_DEFAULT,
    build_input_param,
    choose_checkpoint_patch_profile,
    normalize_linked_libraries,
    validate_legacy_checkpoint_build_environment,
    parse_checkpoint_state,
    parse_fortran_rng_state,
    participant_seed,
    validate_previous_checkpoint,
    validate_resume_restore_log,
    patch_initial_random_seed,
    migrate_legacy_likelihood_checkpoint,
    recompute_min_dll_counter,
)

def test_terminal_iteration_checkpoint_patch_records_evaluated_leave_boundary():
    source = """   if (leave) then
      exit
   end if
"""
    patched = patch_leave_iteration(source)
    assert "if (myrank == 0) last_completed_iter = iter" in patched
    assert patched.count("if (leave) then") == 1
    with pytest.raises(ValueError, match="expected exactly one source anchor"):
        patch_leave_iteration(patched)


def test_rng_restore_is_reapplied_after_initialization_at_optimizer_boundary(tmp_path):
    source = tmp_path / "amica17.f90"
    anchor = """!XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX main loop XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
if (segment_end_iter <= 0) segment_end_iter = max_iter
"""
    source.write_text("call restore_checkpoint_rng\n" + anchor, encoding="utf-8")
    patch_rng_restore_at_optimizer_boundary(tmp_path)
    patched = source.read_text(encoding="utf-8")
    assert patched.count("call restore_checkpoint_rng") == 2
    assert "if (resume_iter > 0) then" in patched
    assert "call MPI_BARRIER(MPI_COMM_WORLD, ierr)" in patched
    assert patched.endswith(anchor)
    with pytest.raises(ValueError, match="already runtime-patched"):
        patch_rng_restore_at_optimizer_boundary(tmp_path)


def test_checkpoint_patch_profile_requires_exact_source_fingerprint():
    current = {"amica17.f90": "current-a", "amica17_header.f90": "header"}
    legacy = {"amica17.f90": "legacy-a", "amica17_header.f90": "header"}
    assert choose_checkpoint_patch_profile(None, {"current": current}) == "current"
    assert choose_checkpoint_patch_profile(
        legacy, {"current": current, "legacy": legacy}
    ) == "legacy"
    assert choose_checkpoint_patch_profile(
        current, {"current": current, "legacy": legacy}
    ) == "current"
    migrated = {"amica17.f90": "migrated-a", "amica17_header.f90": "header"}
    assert choose_checkpoint_patch_profile(
        migrated, {"current": current, "legacy": legacy, "legacy_counter_migrated": migrated}
    ) == "legacy_counter_migrated"
    with pytest.raises(ValueError, match="No supported AMICA source-patch profile"):
        choose_checkpoint_patch_profile(
            {"amica17.f90": "unknown"},
            {"current": current, "legacy": legacy},
        )


def test_linked_library_fingerprint_normalization_ignores_aslr_addresses():
    first = [
        "linux-vdso.so.1 (0x00007ffc12340000)",
        "libopenblas.so.0 => /lib/x86_64-linux-gnu/libopenblas.so.0 (0x00007f1234000000)",
    ]
    second = [
        "linux-vdso.so.1 (0x00007fff98760000)",
        "libopenblas.so.0 => /lib/x86_64-linux-gnu/libopenblas.so.0 (0x00007f9876000000)",
    ]
    assert normalize_linked_libraries(first) == normalize_linked_libraries(second)


def test_legacy_linked_library_hash_migration_requires_original_image_and_packages():
    build = {
        "runner_image_os": "ubuntu26",
        "runner_image_version": "20261214.36",
        "build_packages": {
            "gfortran": "4:15.2.0-5ubuntu1",
            "libopenblas0-pthread": "0.3.32+ds-5",
            "libopenmpi40": "5.0.10-1",
            "binutils": "2.46-3ubuntu2.1",
        },
    }
    validate_legacy_checkpoint_build_environment(build)
    build["runner_image_version"] = "20261215.1"
    with pytest.raises(ValueError, match="original pinned runner image"):
        validate_legacy_checkpoint_build_environment(build)


def test_total_iteration_cap_allows_long_convergence_runs():
    assert TOTAL_ITERATION_CAP_DEFAULT == 100_000


def test_participant_seed_is_stable_and_subject_specific():
    assert participant_seed("sub-033") == participant_seed("sub-033")
    assert participant_seed("sub-033") != participant_seed("sub-034")
    with pytest.raises(ValueError, match="Invalid BIDS"):
        participant_seed("participant-033")


def test_initial_random_seed_patch_installs_full_length_rng_vector(tmp_path):
    source = tmp_path / "amica17.f90"
    source.write_text(
        "program main\n"
        "call random_seed(PUT = c1 * (myrank+1) * (seed+myrank+1))\n"
        "end program\n",
        encoding="utf-8",
    )
    patch_initial_random_seed(tmp_path, 1234567)
    patched = source.read_text(encoding="utf-8")
    assert "call random_seed(put=checkpoint_seed)" in patched
    assert "modulo(1234567 +" in patched
    assert "random_seed(PUT = c1" not in patched


def test_input_param_serializes_global_iteration_coordinates_and_newlines(tmp_path):
    fdt = tmp_path / "input.fdt"
    out = tmp_path / "stage-2"
    prev = tmp_path / "stage-1"
    state = {
        "completed_iter": "400",
        "numeigs": "62",
        "sldet": "1.25",
        "numrej": "0",
        "numdecs": "1",
        "numincs": "0",
        "numrestarts": "0",
        "lrate": "0.001",
        "lrate0": "0.01",
        "rholrate": "0.0001",
        "rholrate0": "0.05",
        "newtrate": "1.0",
    }
    text = build_input_param(
        fdt=fdt,
        outdir=out,
        indir=prev,
        n_channels=63,
        n_samples=8_446_880,
        threads=4,
        total_cap=20_000,
        start_iter=400,
        end_iter=800,
        n_components=62,
        state=state,
    )
    assert text.endswith("\n")
    assert "\n\n" not in text
    rows = text.splitlines()
    assert "max_iter 20000" in rows
    assert "resume_iter 400" in rows
    assert "segment_end_iter 800" in rows
    assert "resume_lrate 0.001" in rows
    assert "load_A 1" in rows
    assert "load_comp_list 1" in rows
    assert "load_sphere 1" in rows
    assert f"indir {prev.resolve()}/" in rows


def test_input_param_fresh_stage_has_deterministic_global_range(tmp_path):
    text = build_input_param(
        fdt=tmp_path / "input.fdt",
        outdir=tmp_path / "stage-1",
        indir=None,
        n_channels=63,
        n_samples=4096,
        threads=2,
        total_cap=20_000,
        start_iter=0,
        end_iter=400,
        n_components=62,
        state=None,
    )
    rows = text.splitlines()
    assert "max_iter 20000" in rows
    assert "resume_iter 0" in rows
    assert "segment_end_iter 400" in rows
    assert "load_A 0" in rows
    assert "load_comp_list 0" in rows


def test_parse_checkpoint_state_requires_all_optimizer_fields(tmp_path):
    state = {
        "completed_iter": "400",
        "numeigs": "62",
        "sldet": "1.25",
        "numrej": "0",
        "numdecs": "1",
        "numincs": "0",
        "numrestarts": "0",
        "lrate": "0.001",
        "lrate0": "0.01",
        "rholrate": "0.0001",
        "rholrate0": "0.05",
        "newtrate": "1.0",
    }
    good = tmp_path / "checkpoint_state.txt"
    good.write_text("".join(f"{key} {value}\n" for key, value in state.items()), encoding="ascii")
    assert parse_checkpoint_state(good) == state
    bad = tmp_path / "incomplete.txt"
    bad.write_text("completed_iter 400\n", encoding="ascii")
    with pytest.raises(ValueError, match="fields mismatch"):
        parse_checkpoint_state(bad)


def test_parameter_warm_start_checkpoint_is_not_accepted_as_exact_state(tmp_path):
    participant = "sub-033"
    summary = {
        "participant_id": participant,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "amica_input_sha256": "a" * 64,
        "convergence_criteria_met": False,
        "optimizer_checkpoint_mode": "parameter_warm_start_only",
        "total_iteration_cap": 20_000,
    }
    (tmp_path / "amica_stage_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="optimizer_checkpoint_mode"):
        validate_previous_checkpoint(tmp_path, participant, "a" * 64, 20_000, 63)


def test_fortran_rng_checkpoint_accepts_signed_int32_state_words(tmp_path):
    rng = tmp_path / "checkpoint_rng_state.txt"
    values = [-1773993640, 2123045924, -2067329395, 625885089,
              1599246958, 40670565, -1347374959, -1130606893]
    rng.write_text("8\n" + "".join(f"{value}\n" for value in values), encoding="ascii")
    assert parse_fortran_rng_state(rng) == values


def test_fortran_rng_checkpoint_rejects_out_of_range_default_integer(tmp_path):
    rng = tmp_path / "checkpoint_rng_state.txt"
    rng.write_text("2\n-2147483649\n2147483648\n", encoding="ascii")
    with pytest.raises(ValueError, match="signed 32-bit DEFAULT INTEGER range"):
        parse_fortran_rng_state(rng)


def test_fortran_rng_checkpoint_rejects_malformed_size_and_non_integer(tmp_path):
    rng = tmp_path / "checkpoint_rng_state.txt"
    rng.write_text("2\n1\n", encoding="ascii")
    with pytest.raises(ValueError, match="Malformed"):
        parse_fortran_rng_state(rng)
    rng.write_text("1\nnot-an-integer\n", encoding="ascii")
    with pytest.raises(ValueError, match="non-integer"):
        parse_fortran_rng_state(rng)


def test_resume_restore_log_accepts_fortran_list_directed_integer_spacing():
    log = (
        " Restored LL prefix through iteration          400\n"
        " Restored AMICA RNG checkpoint with seed vector size            8\n"
    )
    validate_resume_restore_log(log, 400)


def test_resume_restore_log_rejects_missing_exact_state_restore():
    with pytest.raises(RuntimeError, match="LL_history_restored=False"):
        validate_resume_restore_log(
            "Restored AMICA RNG checkpoint with seed vector size 8\n", 400
        )


def test_negative_likelihood_increment_does_not_count_as_small_improvement():
    source = """         if (use_min_dll) then
             if ((LL(iter) - LL(iter-1)) < min_dll) then
                 numincs = numincs + 1
                 if (numincs > maxincs) then
                    leave = .true.
                    print *, 'Exiting because likelihood increasing by less than ', min_dll, ' for more than ', maxincs, ' iterations ...'
                    write(20,"(a,e13.5,a,i6,a)") 'Exiting because likelihood increasing by less than ', min_dll, ' for more than ', maxincs, &
                         ' iterations ...'
                end if
             else
                numincs = 0
             end if 
         end if
"""
    patched = patch_likelihood_increment_counter(source)
    assert "(LL(iter) - LL(iter-1)) >= dble(0.0)" in patched
    assert "(LL(iter) - LL(iter-1)) < min_dll" in patched
    assert "numincs = numincs + 1" in patched
    assert "numincs = 0" in patched
    assert "numincs > maxincs" in patched
    assert "min_dll" in patched
    assert "lrate" not in patched


def test_likelihood_increment_counter_patch_requires_exact_single_anchor():
    with pytest.raises(ValueError, match="expected exactly one source anchor"):
        patch_likelihood_increment_counter("no matching AMICA source block")


def _make_legacy_migration_fixture(root: Path):
    import hashlib

    root.mkdir()
    state = {
        "completed_iter": "4", "numeigs": "1", "sldet": "-1.25",
        "numrej": "0", "numdecs": "1", "numincs": "6",
        "numrestarts": "0", "lrate": "0.0078125", "lrate0": "0.01",
        "rholrate": "0.0001", "rholrate0": "0.0007", "newtrate": "0.015625",
    }
    (root / "checkpoint_state.txt").write_text(
        "".join(f"{key} {value}\n" for key, value in state.items()), encoding="ascii"
    )
    (root / "checkpoint_rng_state.txt").write_text("2\n123\n-456\n", encoding="ascii")
    ll = np.array([-1.0, -0.99999999995, -0.99999999994, -1.0001,
                   0.0, 0.0], dtype="<f8")
    ll.tofile(root / "LL")
    names = ("A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta", "rho", "comp_list")
    for name in names:
        (root / name).write_bytes((name + "-protected").encode("ascii"))
    legacy_hashes = {
        "amica17.f90": "a" * 64, "amica17_header.f90": "b" * 64,
        "funmod2.f90": "c" * 64, "vrda_gnu_compat.f90": "d" * 64,
    }
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.iterdir() if path.is_file()
    }
    (root / "sha256_manifest.json").write_text(json.dumps(hashes), encoding="utf-8")
    state_hash = hashlib.sha256((root / "checkpoint_state.txt").read_bytes()).hexdigest()
    rng_hash = hashlib.sha256((root / "checkpoint_rng_state.txt").read_bytes()).hexdigest()
    summary = {
        "participant_id": "sub-096", "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT, "full_recording": True,
        "amica_input_sha256": "e" * 64, "optimizer_checkpoint_mode": "exact_state_v1",
        "optimizer_checkpoint_version": 1, "total_iteration_cap": 6,
        "checkpoint_patch_profile": "legacy", "convergence_criteria_met": True,
        "stop_reason": "likelihood_increment_threshold",
        "legacy_terminal_iteration_reconciled": True,
        "patched_source_sha256": legacy_hashes, "optimizer_iteration_end": 4,
        "cumulative_stage_iteration_count": 4, "runtime_thresholds": {"min dll": 1e-10},
        "optimizer_state_values": state.copy(), "checkpoint_state_sha256": state_hash,
        "checkpoint_rng_state_sha256": rng_hash,
        "output_sha256": {"checkpoint_state.txt": state_hash},
        "fit_usable_for_component_review": False,
    }
    (root / "amica_stage_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return legacy_hashes, state, hashes


def test_recompute_min_dll_counter_resets_on_negative_and_large_increments():
    ll = np.array([-1.0, -0.99999999995, -0.99999999994, -1.0,
                   -0.99999999995, -0.99999999994], dtype=float)
    assert recompute_min_dll_counter(ll, 6, 1e-10) == 2


def test_legacy_checkpoint_migration_changes_only_counter_and_audit_metadata(tmp_path):
    import hashlib

    source = tmp_path / "legacy"
    destination = tmp_path / "migrated"
    legacy_hashes, old_state, _ = _make_legacy_migration_fixture(source)
    migrated_hashes = dict(legacy_hashes, **{"amica17.f90": "f" * 64})
    audit = migrate_legacy_likelihood_checkpoint(
        source, destination, participant_id="sub-096", input_sha="e" * 64,
        total_cap=6, legacy_source_hashes=legacy_hashes,
        migrated_source_hashes=migrated_hashes,
    )
    new_state = parse_checkpoint_state(destination / "checkpoint_state.txt")
    assert new_state["numincs"] == "0"
    assert {k: v for k, v in new_state.items() if k != "numincs"} == {
        k: v for k, v in old_state.items() if k != "numincs"
    }
    assert (source / "checkpoint_state.txt").read_text() != (destination / "checkpoint_state.txt").read_text()
    assert (source / "checkpoint_rng_state.txt").read_bytes() == (destination / "checkpoint_rng_state.txt").read_bytes()
    for name in ("A", "W", "S", "mean", "c", "gm", "alpha", "mu", "sbeta", "rho", "LL", "comp_list"):
        assert (source / name).read_bytes() == (destination / name).read_bytes()
    migrated_summary = json.loads((destination / "amica_stage_summary.json").read_text())
    original_summary = json.loads((source / "amica_stage_summary.json").read_text())
    assert original_summary["convergence_criteria_met"] is True
    assert migrated_summary["convergence_criteria_met"] is False
    assert migrated_summary["stop_reason"] == "legacy_likelihood_increment_false_positive_reclassified"
    assert migrated_summary["optimizer_state_values"]["numincs"] == "0"
    assert migrated_summary["checkpoint_patch_profile"] == "legacy_counter_migrated"
    assert audit["old_numincs"] == 6 and audit["recomputed_numincs"] == 0
    manifest = json.loads((destination / "sha256_manifest.json").read_text())
    assert manifest["checkpoint_state.txt"] == hashlib.sha256(
        (destination / "checkpoint_state.txt").read_bytes()
    ).hexdigest()


def test_legacy_checkpoint_migration_rejects_source_fingerprint_mismatch(tmp_path):
    source = tmp_path / "legacy"
    destination = tmp_path / "migrated"
    legacy_hashes, _, _ = _make_legacy_migration_fixture(source)
    wrong = dict(legacy_hashes, **{"amica17.f90": "0" * 64})
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        migrate_legacy_likelihood_checkpoint(
            source, destination, participant_id="sub-096", input_sha="e" * 64,
            total_cap=6, legacy_source_hashes=wrong,
            migrated_source_hashes=legacy_hashes,
        )
    assert not destination.exists()


def test_legacy_checkpoint_migration_rejects_damaged_ll_history_even_with_updated_manifest(tmp_path):
    import hashlib

    source = tmp_path / "legacy"
    destination = tmp_path / "migrated"
    legacy_hashes, _, _ = _make_legacy_migration_fixture(source)
    np.array([-1.0, -0.99999999995, 0.0, -0.99999999993, 0.0, 0.0], dtype="<f8").tofile(source / "LL")
    manifest = json.loads((source / "sha256_manifest.json").read_text())
    manifest["LL"] = hashlib.sha256((source / "LL").read_bytes()).hexdigest()
    (source / "sha256_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="damaged LL history"):
        migrate_legacy_likelihood_checkpoint(
            source, destination, participant_id="sub-096", input_sha="e" * 64,
            total_cap=6, legacy_source_hashes=legacy_hashes,
            migrated_source_hashes=legacy_hashes,
        )
    assert not destination.exists()


def test_legacy_checkpoint_migration_refuses_non_false_positive_stop(tmp_path):
    source = tmp_path / "legacy"
    destination = tmp_path / "migrated"
    legacy_hashes, _, _ = _make_legacy_migration_fixture(source)
    summary_path = source / "amica_stage_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["stop_reason"] = "gradient_norm_threshold"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance mismatch: stop_reason"):
        migrate_legacy_likelihood_checkpoint(
            source, destination, participant_id="sub-096", input_sha="e" * 64,
            total_cap=6, legacy_source_hashes=legacy_hashes,
            migrated_source_hashes=legacy_hashes,
        )
