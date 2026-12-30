#!/usr/bin/env python3
"""Migration-only verification for the archived sub-096 AMICA checkpoint.

This stages the immutable checkpoint, restores its manifest-listed run log from
the result archive, migrates only the staged copy, and verifies protected bytes.
It never compiles or executes AMICA and never writes to either source checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_amica_optimizer_checkpoint_stage import (
    FLOAT_FILES,
    migrate_legacy_likelihood_checkpoint,
    parse_checkpoint_state,
    participant_seed,
    prepare_patched_source_profiles,
    sha256,
)

PARTICIPANT = "sub-096"
EXPECTED_LOG_SHA256 = "ee03936ba16abea4627e5d81ab5347885c81bc5a4f01e91982155a6eab13ddeb"
EXPECTED_INPUT_SHA256 = "c6520e4f0cbb35eb787395fde0738f994bd8b15924c4450375b4ac02001ee973"
PROTECTED = (
    "input.param", "amica_run.log", "LL", "checkpoint_rng_state.txt",
    "comp_list", *FLOAT_FILES[:-1],
)


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix().encode("utf-8")
        h.update(len(rel).to_bytes(8, "big"))
        h.update(rel)
        h.update(bytes.fromhex(sha256(path)))
    return h.hexdigest()


def verify(args: argparse.Namespace) -> dict:
    checkpoint = args.checkpoint_dir.resolve()
    log = args.run_log.resolve()
    upstream = args.upstream_source_dir.resolve()
    if not checkpoint.is_dir() or not log.is_file() or not upstream.is_dir():
        raise FileNotFoundError("Checkpoint, archived log, and pinned upstream source are required")
    if sha256(log) != EXPECTED_LOG_SHA256:
        raise ValueError("Archived sub-096 run log does not match the manifest-pinned SHA-256")

    summary_path = checkpoint / "amica_stage_summary.json"
    manifest_path = checkpoint / "sha256_manifest.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("amica_run.log") != EXPECTED_LOG_SHA256:
        raise ValueError("Checkpoint manifest does not pin the recovered run log")
    if summary.get("participant_id") != PARTICIPANT:
        raise ValueError("Unexpected participant in checkpoint summary")
    if summary.get("amica_input_sha256") != EXPECTED_INPUT_SHA256:
        raise ValueError("Prepared AMICA input fingerprint differs from the archived sub-096 input")
    seed = participant_seed(PARTICIPANT)
    if summary.get("random_seed") != seed:
        raise ValueError("Participant seed differs from archived checkpoint")

    before_tree = tree_digest(checkpoint)
    with tempfile.TemporaryDirectory(prefix="amica-sub096-migration-only-") as tmp:
        work = Path(tmp)
        staged = work / "staged-checkpoint"
        migrated = work / "migrated-checkpoint"
        shutil.copytree(checkpoint, staged)
        shutil.copy2(log, staged / "amica_run.log")

        # Verify every manifest entry after restoring the independently hashed log.
        for name, digest in manifest.items():
            p = staged / name
            if not p.is_file() or sha256(p) != digest:
                raise ValueError(f"Staged checkpoint manifest validation failed: {name}")

        _, hashes = prepare_patched_source_profiles(
            upstream, work / "source-profiles", seed
        )
        legacy_hashes = hashes["legacy"]
        if legacy_hashes != summary.get("patched_source_sha256"):
            raise ValueError("Reconstructed legacy source fingerprint differs from checkpoint")
        audit = migrate_legacy_likelihood_checkpoint(
            staged,
            migrated,
            participant_id=PARTICIPANT,
            input_sha=EXPECTED_INPUT_SHA256,
            total_cap=int(summary["total_iteration_cap"]),
            legacy_source_hashes=legacy_hashes,
            migrated_source_hashes=hashes["legacy_counter_migrated"],
        )

        old_state = parse_checkpoint_state(staged / "checkpoint_state.txt")
        new_state = parse_checkpoint_state(migrated / "checkpoint_state.txt")
        if old_state["numincs"] != "6" or new_state["numincs"] != "0":
            raise ValueError(
                f"Unexpected counter migration: {old_state['numincs']} -> {new_state['numincs']}"
            )
        for key in old_state:
            if key != "numincs" and old_state[key] != new_state[key]:
                raise ValueError(f"Optimizer state changed outside numincs: {key}")
        old_state_text = (staged / "checkpoint_state.txt").read_text(encoding="ascii")
        new_state_text = (migrated / "checkpoint_state.txt").read_text(encoding="ascii")
        old_lines, new_lines = old_state_text.splitlines(), new_state_text.splitlines()
        old_counter = [line for line in old_lines if line.split()[:1] == ["numincs"]]
        new_counter = [line for line in new_lines if line.split()[:1] == ["numincs"]]
        if len(old_counter) != 1 or len(new_counter) != 1:
            raise ValueError("Checkpoint state must contain exactly one numincs line")
        if [line for line in old_lines if line.split()[:1] != ["numincs"]] != [line for line in new_lines if line.split()[:1] != ["numincs"]]:
            raise ValueError("Checkpoint state text changed beyond the numincs line")

        protected_checks = {}
        for name in PROTECTED:
            a, b = staged / name, migrated / name
            protected_checks[name] = (
                a.is_file() and b.is_file()
                and a.read_bytes() == b.read_bytes()
            )
        if not all(protected_checks.values()):
            raise ValueError("One or more protected model/LL/RNG/input/log files changed")

        migrated_manifest = json.loads((migrated / "sha256_manifest.json").read_text())
        for name, digest in migrated_manifest.items():
            p = migrated / name
            if not p.is_file() or sha256(p) != digest:
                raise ValueError(f"Migrated checkpoint manifest validation failed: {name}")

        migrated_summary = json.loads((migrated / "amica_stage_summary.json").read_text())
        if migrated_summary.get("convergence_criteria_met") is not False:
            raise ValueError("False-positive convergence classification was not revoked")
        if migrated_summary.get("fit_usable_for_component_review") is not False:
            raise ValueError("Migration incorrectly enabled component review")

        report = {
            "status": "pass",
            "mode": "migration-only; no AMICA compilation or execution",
            "participant_id": PARTICIPANT,
            "original_checkpoint_tree_sha256_before": before_tree,
            "original_checkpoint_tree_sha256_after": tree_digest(checkpoint),
            "original_checkpoint_unchanged": before_tree == tree_digest(checkpoint),
            "recovered_log_sha256": sha256(log),
            "log_manifest_match": True,
            "legacy_source_fingerprint_match": True,
            "old_numincs": int(old_state["numincs"]),
            "recomputed_numincs": int(new_state["numincs"]),
            "convergence_criteria_met": False,
            "fit_usable_for_component_review": False,
            "protected_file_byte_identical": protected_checks,
            "optimizer_fields_other_than_numincs_identical": True,
            "migrated_manifest_valid": True,
            "migration_audit": audit,
            "amica_binary_executed": False,
            "amica_iterations_executed": 0,
            "component_review_packet_created": False,
        }
        if not report["original_checkpoint_unchanged"]:
            raise ValueError("Original checkpoint checkout changed during migration-only verification")
        return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--run-log", type=Path, required=True)
    p.add_argument("--upstream-source-dir", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    result = verify(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
