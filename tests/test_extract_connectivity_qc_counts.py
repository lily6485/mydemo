import importlib.util
from pathlib import Path

import numpy as np
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "extract_connectivity.py"
_SPEC = importlib.util.spec_from_file_location("extract_connectivity", _SCRIPT)
_EXTRACTOR = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXTRACTOR)


def test_valid_epoch_count_uses_annotation_retained_epochs_before_balancing():
    retained = {
        (1, "memory"): np.arange(28),
        (1, "control"): np.arange(30),
        (2, "memory"): np.arange(25),
        (2, "control"): np.arange(29),
        (3, "memory"): np.arange(30),
        (3, "control"): np.arange(27),
    }
    counts = _EXTRACTOR.summarize_available_epoch_counts(retained, [1, 2, 3])
    assert counts == {
        "memory_available_epoch_count": 83,
        "passive_available_epoch_count": 86,
        "valid_epoch_count": 169,
    }


def test_valid_epoch_count_is_independent_of_equal_network_draw_size():
    retained = {
        (1, "memory"): np.arange(30),
        (1, "control"): np.arange(29),
        (2, "memory"): np.arange(27),
        (2, "control"): np.arange(30),
    }
    counts = _EXTRACTOR.summarize_available_epoch_counts(retained, [1, 2])
    # The network estimator may draw a fixed 25 per cell (100 total here),
    # but the baseline QC covariate preserves the 116 actually retained.
    assert counts["valid_epoch_count"] == 116
    network_used = 25 * 2 * len([1, 2])
    assert network_used == 100
    assert counts["valid_epoch_count"] != network_used


def test_valid_epoch_count_rejects_missing_block_condition_cells():
    retained = {
        (1, "memory"): np.arange(5),
        (1, "control"): np.arange(5),
    }
    with pytest.raises(ValueError, match="Missing retained-epoch counts"):
        _EXTRACTOR.summarize_available_epoch_counts(retained, [1, 2])


def test_valid_epoch_count_rejects_empty_or_repeated_source_blocks():
    retained = {(1, "memory"): [], (1, "control"): []}
    with pytest.raises(ValueError, match="non-empty and unique"):
        _EXTRACTOR.summarize_available_epoch_counts(retained, [])
    with pytest.raises(ValueError, match="non-empty and unique"):
        _EXTRACTOR.summarize_available_epoch_counts(retained, [1, 1])
