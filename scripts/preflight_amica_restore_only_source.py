#!/usr/bin/env python3
"""Print exact test-only source deltas for AMICA restore-only patch review."""
from __future__ import annotations
import argparse
import difflib
import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.patch_amica_checkpoint_support import apply_patch
from scripts.run_amica_optimizer_checkpoint_stage import (\n    patch_initial_random_seed, prepare_patched_source_profiles, write_gnu_vector_math_compat,\n)

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--upstream-source-dir", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="amica-restore-patch-preflight-") as tmp:
        work = Path(tmp)
        profiles, hashes = prepare_patched_source_profiles(args.upstream_source_dir, work / "profiles", 28387861)
        restore = work / "restore-only"
        apply_patch(
            args.upstream_source_dir, restore,
            terminal_iteration_checkpoint_fix=False,
            likelihood_counter_fix=True,
            restore_only=True,
        )
        patch_initial_random_seed(restore, 28387861)
        write_gnu_vector_math_compat(restore)
        for name in ("amica17.f90", "amica17_header.f90", "funmod2.f90", "vrda_gnu_compat.f90"):
            base = (profiles["legacy_counter_migrated"] / name).read_text()
            candidate = (restore / name).read_text()
            diff = "".join(difflib.unified_diff(
                base.splitlines(keepends=True), candidate.splitlines(keepends=True),
                fromfile="migrated-profile/" + name, tofile="restore-only/" + name,
            ))
            print("===== SOURCE DELTA: " + name + " =====")
            print(diff if diff else "(identical)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
