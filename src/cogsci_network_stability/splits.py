"""Pre-specified, non-overlapping block splits for split-half stability.

The nine-block primary cohort uses every block in the odd/even split. The
front/back split excludes the central block to separate early and late halves.
The eight-block sensitivity participant uses all eight blocks in both splits.
"""
from __future__ import annotations


def block_splits(n_blocks: int) -> dict[str, tuple[list[int], list[int]]]:
    """Return blueprint-aligned odd/even and front/back block partitions."""
    if n_blocks == 9:
        return {
            "odd_even": ([1, 3, 5, 7, 9], [2, 4, 6, 8]),
            "front_back": ([1, 2, 3, 4], [6, 7, 8, 9]),
        }
    if n_blocks == 8:
        return {
            "odd_even": ([1, 3, 5, 7], [2, 4, 6, 8]),
            "front_back": ([1, 2, 3, 4], [5, 6, 7, 8]),
        }
    raise ValueError(f"Only complete 8- or 9-block recordings are supported; got {n_blocks}")


def block_split_manifest(n_blocks: int) -> dict[str, dict[str, object]]:
    """Serialize split membership and explicitly identify unused blocks."""
    splits = block_splits(n_blocks)
    return {
        name: {
            "half_A": list(half_a),
            "half_B": list(half_b),
            "n_blocks_A": len(half_a),
            "n_blocks_B": len(half_b),
            "unused_blocks": sorted(set(range(1, n_blocks + 1)) - set(half_a) - set(half_b)),
            "all_blocks_used_across_halves": set(half_a).union(half_b) == set(range(1, n_blocks + 1)),
        }
        for name, (half_a, half_b) in splits.items()
    }


def validate_block_design(trials) -> dict[str, object]:
    """Validate 18 sequences per block and the 3-control/12-memory/3-control design."""
    report: dict[str, object] = {"valid": True, "errors": []}
    errors: list[str] = []
    if trials.empty:
        errors.append("no trial sequences")
    for block, g in trials.groupby("block", sort=True):
        if len(g) != 18:
            errors.append(f"block {block}: expected 18 sequences, found {len(g)}")
        if int((g.condition == "control").sum()) != 6:
            errors.append(f"block {block}: expected 6 control sequences")
        if int((g.condition == "memory").sum()) != 12:
            errors.append(f"block {block}: expected 12 memory sequences")
        for cond, expected in (("control", 2), ("memory", 4)):
            for length in (5, 9, 13):
                n = int(((g.condition == cond) & (g.sequence_length == length)).sum())
                if n != expected:
                    errors.append(
                        f"block {block}: expected {expected} {cond} trials of length {length}, found {n}"
                    )
    n_blocks = int(trials.block.nunique()) if not trials.empty else 0
    if n_blocks not in (8, 9):
        errors.append(f"expected 8 or 9 complete blocks, found {n_blocks}")
    report["valid"] = not errors
    report["errors"] = errors
    report["n_blocks"] = n_blocks
    return report
