import importlib.util
from pathlib import Path

import numpy as np


def _load_inspector():
    source = Path(__file__).resolve().parents[1] / "scripts" / "inspect_eeglab_set_metadata.py"
    spec = importlib.util.spec_from_file_location("inspect_eeglab_set_metadata", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_empty_eeglab_ica_placeholders_are_not_reported_as_decomposition():
    module = _load_inspector()
    state = module.summarize_ica_state({
        "icaweights": np.empty((0,)),
        "icasphere": np.empty((0,)),
        "icawinv": np.empty((0,)),
        "icachansind": np.empty((0,)),
        "reject": {"gcompreject": np.empty((0,))},
    })
    assert state["has_ica_decomposition"] is False
    assert state["component_rejection_mask_key_present"] is True
    assert state["component_rejection_mask_present"] is False
    assert state["n_rejected_components"] is None


def test_nonempty_ica_matrices_and_component_mask_are_reported():
    module = _load_inspector()
    state = module.summarize_ica_state({
        "icaweights": np.ones((3, 8)),
        "icasphere": np.eye(8),
        "icawinv": np.ones((8, 3)),
        "icachansind": np.arange(8),
        "reject": {"gcompreject": np.array([0, 1, 0])},
    })
    assert state["has_ica_decomposition"] is True
    assert state["component_rejection_mask_present"] is True
    assert state["rejected_component_indices_zero_based"] == [1]
    assert state["n_rejected_components"] == 1
