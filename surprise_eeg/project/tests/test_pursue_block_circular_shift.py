import numpy as np
import pandas as pd
import pytest

from scripts.pursue_block_circular_shift import (
    PREDICTORS,
    circular_shift_predictors,
    validate_complete_blocks,
)


def make_raw(n_subjects=2):
    rows = []
    for s in range(n_subjects):
        subject = f"sub-{s+1:04d}"
        for block in range(1, 6):
            for trial in range((block - 1) * 40 + 1, block * 40 + 1):
                row = {
                    "subject": subject,
                    "candidate_block_index_from_digit1_runs": block,
                    "candidate_task_trial_index": trial,
                    "included_primary": trial % 7 != 0,
                    "CzPz_mean_300_600_uV": float(s + block + trial / 10),
                    "target_status": "rare_target" if trial % 5 == 0 else "frequent_nontarget",
                    "physical_category_index": (trial + block) % 5 + 1,
                    "rt_s": 0.3 + trial / 1000,
                    "same_category_as_previous": int(trial > 1 and trial % 5 == 1),
                }
                for j, name in enumerate(PREDICTORS):
                    row[name] = float((trial * (j + 1) + block + s) % 41)
                rows.append(row)
    return pd.DataFrame(rows)


def test_validate_requires_complete_original_five_by_forty_blocks():
    raw = make_raw()
    validate_complete_blocks(raw)
    with pytest.raises(ValueError, match="40 consecutive original trials"):
        validate_complete_blocks(raw.drop(raw.index[0]))


def test_circular_shift_rotates_predictors_jointly_inside_each_block_only():
    raw = make_raw()
    rng = np.random.default_rng(42)
    shifted, offsets = circular_shift_predictors(raw, rng)
    assert len(offsets) == 10
    assert all(1 <= row["offset_trials"] <= 39 for row in offsets)
    identity = [
        "subject", "candidate_block_index_from_digit1_runs",
        "candidate_task_trial_index", "included_primary",
    ]
    pd.testing.assert_frame_equal(shifted[identity], raw[identity])
    for (subject, block), original in raw.groupby(
        ["subject", "candidate_block_index_from_digit1_runs"]
    ):
        result = shifted[
            shifted.subject.eq(subject)
            & shifted.candidate_block_index_from_digit1_runs.eq(block)
        ].sort_values("candidate_task_trial_index")
        original = original.sort_values("candidate_task_trial_index")
        offset = next(
            x["offset_trials"] for x in offsets
            if x["subject"] == subject and x["block"] == block
        )
        expected = np.roll(original[PREDICTORS].to_numpy(float), offset, axis=0)
        assert np.array_equal(result[PREDICTORS].to_numpy(float), expected)


def test_rotation_does_not_change_excluded_trials_or_inclusion_mask():
    raw = make_raw()
    shifted, _ = circular_shift_predictors(raw, np.random.default_rng(7))
    assert shifted.included_primary.equals(raw.included_primary)
    excluded = ~raw.included_primary
    assert int(excluded.sum()) > 0
    assert len(shifted) == len(raw)
    # Values in excluded positions are still part of the rotated complete block.
    assert shifted.loc[excluded, PREDICTORS].notna().all().all()


def test_shift_is_reproducible_from_fixed_seed():
    raw = make_raw()
    a, offsets_a = circular_shift_predictors(raw, np.random.default_rng(20261229))
    b, offsets_b = circular_shift_predictors(raw, np.random.default_rng(20261229))
    pd.testing.assert_frame_equal(a, b)
    assert offsets_a == offsets_b
