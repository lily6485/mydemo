#!/usr/bin/env python3
"""Build-only compatibility preflight for the sub-096 legacy checkpoint.

This script recreates the legacy and counter-migrated source profiles and
compiles the migrated profile. It NEVER executes the AMICA binary and never
opens or modifies a checkpoint directory.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

# When invoked as ``python scripts/<name>.py``, Python puts only the scripts
# directory on sys.path. Add the repository root and import the sibling module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempfile

from patch_amica_checkpoint_support import patch_rng_restore_at_optimizer_boundary
from run_amica_optimizer_checkpoint_stage import (
    AMICA_COMMIT,
    LEGACY_BUILD_PACKAGES,
    compile_checkpoint_binary,
    participant_seed,
    prepare_patched_source_profiles,
    sha256,
    validate_legacy_checkpoint_build_environment,
)

EXPECTED = {
    "participant_id": "sub-096",
    "random_seed": 28387861,
    "upstream_amica_commit": "2b364cd4a995c057a06409de55f0b8ada8a0f1d8",
    "compiler_version": "GNU Fortran (Ubuntu 15.2.0-16ubuntu1) 15.2.0",
    "runner_image_os": "ubuntu26",
    "runner_image_version": "20261214.36.1",
    "build_packages": {
        "gfortran": "4:15.2.0-5ubuntu1",
        "libopenblas0-pthread": "0.3.32+ds-5",
        "libopenmpi40": "5.0.10-1",
        "binutils": "2.46-3ubuntu2.1",
    },
    "linked_libraries_sha256": "5d46e4c401713d8d0dd90998b30eb9a28226bd18251248192057b13ec2e3b3c1",
    "legacy_source_sha256": {
        "amica17.f90": "05a73070941efa87dbb57e0db8972443c0e1672a753fb158f1800bf1386eacaf",
        "amica17_header.f90": "a41ed63c6996cf736ad4ae41e560b8ec5c20e3242d94330c6fd32aaf9c0d0c31",
        "funmod2.f90": "fa4998d4de330e83d3df15b5f3b8e5018a6bbabb8aabf496dfef48ff4daf4858",
        "vrda_gnu_compat.f90": "e745a64326dcc4258fd5c9ff675783ee389b252b504463d7a5a63c5b7d3022c0",
    },
}

def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-source-dir", type=Path, required=True)
    args = parser.parse_args()

    if AMICA_COMMIT != EXPECTED["upstream_amica_commit"]:
        raise RuntimeError(f"Runner pins unexpected AMICA commit: {AMICA_COMMIT}")
    if not args.upstream_source_dir.is_dir():
        raise FileNotFoundError(args.upstream_source_dir)

    seed = participant_seed(EXPECTED["participant_id"])
    if seed != EXPECTED["random_seed"]:
        raise RuntimeError(f"Participant seed mismatch: {seed}")

    with tempfile.TemporaryDirectory(prefix="amica-sub096-build-preflight-") as temp:
        root = Path(temp)
        profiles, hashes = prepare_patched_source_profiles(
            args.upstream_source_dir, root / "profiles", seed
        )
        if hashes["legacy"] != EXPECTED["legacy_source_sha256"]:
            raise RuntimeError(
                "Recreated legacy source fingerprint differs from archived checkpoint: "
                + json.dumps(hashes["legacy"], sort_keys=True)
            )
        # The migration profile is constructed by changing only the LL counter
        # block; prepare_patched_source_profiles independently enforces this.
        runtime_source = profiles["legacy_counter_migrated"]
        patch_rng_restore_at_optimizer_boundary(runtime_source)
        runtime_hashes = {name: sha256(runtime_source / name) for name in hashes["legacy_counter_migrated"]}
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        env["OMP_DYNAMIC"] = "FALSE"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        build = compile_checkpoint_binary(
            profiles["legacy_counter_migrated"],
            root / "amica17-checkpoint-build-only",
            "mpifort",
            env,
        )

    validate_legacy_checkpoint_build_environment(EXPECTED)
    comparisons = {
        "compiler_version": build["compiler_version"] == EXPECTED["compiler_version"],
        "runner_image_os": build["runner_image_os"] == EXPECTED["runner_image_os"],
        "runner_image_version": build["runner_image_version"] == EXPECTED["runner_image_version"],
        "build_packages": build["build_packages"] == EXPECTED["build_packages"],
        "linked_libraries_sha256": build["linked_libraries_sha256"] == EXPECTED["linked_libraries_sha256"],
        "legacy_source_sha256": hashes["legacy"] == EXPECTED["legacy_source_sha256"],
    }
    report = {
        "status": "pass" if all(comparisons.values()) else "fail",
        "mode": "compile-only; AMICA executable was not run",
        "participant_id": EXPECTED["participant_id"],
        "upstream_amica_commit": AMICA_COMMIT,
        "seed": seed,
        "comparisons": comparisons,
        "actual_build": build,
        "legacy_source_sha256": hashes["legacy"],
        "migrated_source_sha256": hashes["legacy_counter_migrated"],
        "runtime_source_sha256": runtime_hashes,
        "checkpoint_files_read_or_modified": False,
        "checkpoint_model_and_rng_restore": "not exercised by this build-only gate; runtime validation remains mandatory",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all(comparisons.values()) else 1

if __name__ == "__main__":
    raise SystemExit(main())
