import numpy as np
import pandas as pd
import pytest

from scripts.pursue_circular_shift_negative_control import circular_shift_within_blocks


def make_block():
    return pd.DataFrame({
        "subject": ["s1"] * 40 + ["s2"] * 40,
        "block": [1] * 40 + [1] * 40,
        "trial": list(range(1, 41)) * 2,
        "x": list(range(40)) + list(range(100, 140)),
    })


def test_shift_preserves_values_and_stays_within_subject_block():
    data = make_block()
    shifted, offsets = circular_shift_within_blocks(
        data, "x", rng=np.random.default_rng(20261231)
    )
    assert len(offsets) == 2
    assert all(1 <= row["offset"] <= 39 for row in offsets)
    assert sorted(shifted.iloc[:40].tolist()) == list(range(40))
    assert sorted(shifted.iloc[40:].tolist()) == list(range(100, 140))
    assert set(shifted.iloc[:40]).isdisjoint(set(shifted.iloc[40:]))


def test_shift_rejects_incomplete_or_duplicate_trial_block():
    data = make_block().iloc[:-1].copy()
    with pytest.raises(ValueError, match="exactly 40 unique trials"):
        circular_shift_within_blocks(data, "x", rng=np.random.default_rng(1))
