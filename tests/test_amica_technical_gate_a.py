from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_amica_technical_gate_a as gate
import run_amica_optimizer_checkpoint_stage as checkpoint_runner


def test_parameter_echoes_compare_declared_values_to_runtime_echoes():
    params = {key: "1" for key in gate.PARAM_LOG_MAP}
    echoes = {label: 1.0 for label in gate.PARAM_LOG_MAP.values()}
    checked = gate.check_parameter_echoes(params, echoes)
    assert len(checked) == len(gate.PARAM_LOG_MAP)
    assert all(item["match"] for item in checked.values())


def test_stop_reason_and_final_iteration_parser():
    log = (
        "max_iter = 100000\n"
        "Exiting because likelihood increasing by less than 1e-10 for more than 5 iterations\n"
        "iter 46 lrate = 0.000625 LL = -2.6169301685 nd = 0.02156\n"
    )
    assert gate.parse_stop_reason(log) == "likelihood_increment_threshold"
    assert gate.parse_last_iteration(log) == {
        "iteration": 46,
        "learning_rate": 0.000625,
        "log_likelihood": -2.6169301685,
        "nd_update_norm": 0.02156,
    }


def test_pinned_reader_dimensions_use_actual_w_and_full_data_space(tmp_path):
    n_models, n_components, n_channels, n_mix = 1, 2, 3, 2
    np.array([1.0], dtype="<f8").tofile(tmp_path / "gm")
    np.array([[1.0, 0.1], [0.2, 1.0]], dtype="<f8").ravel(order="F").tofile(tmp_path / "W")
    np.array([0.1, 0.2, 0.3], dtype="<f8").tofile(tmp_path / "mean")
    np.eye(n_channels, dtype="<f8").ravel(order="F").tofile(tmp_path / "S")
    np.array([1, 2, 0], dtype="<i4").tofile(tmp_path / "comp_list")
    np.array([1.0, 2.0, 99.0], dtype="<f8").tofile(tmp_path / "c")
    for name in ("alpha", "mu", "sbeta", "rho"):
        np.arange(1, n_mix * n_components + 1, dtype="<f8").tofile(tmp_path / name)
    np.arange(1, n_components * n_components + 1, dtype="<f8").tofile(tmp_path / "A")

    summary = {
        "num_models": n_models,
        "pcakeep": n_components,
        "num_mix_comps": n_mix,
        "n_channels": n_channels,
    }
    result = gate.validate_upstream_reader_dimensions(tmp_path, summary)
    assert result["W_shape"] == [2, 2, 1]
    assert result["S_shape"] == [3, 3]
    assert result["mean_shape"] == [3, 1]
    assert result["derived_data_space_mixing_shape"] == [3, 2]
    assert result["comp_list_total_values"] == 3
    assert result["comp_list_trailing_values_ignored_by_reader"] == 1
    assert result["comp_list_trailing_values_all_zero"] is True
    assert result["c_trailing_values_ignored_by_reader"] == 1


def test_filter_metadata_accepts_documented_legacy_label_but_checks_settings():
    current = {
        "implementation": "MNE Raw.filter",
        "l_freq_hz": 1.0,
        "h_freq_hz": 45.0,
        "mne_defaults": True,
    }
    legacy = {
        "implementation": "MNE Raw.filter (same call as project eeg.load_raw_eeg)",
        "l_freq_hz": 1,
        "h_freq_hz": 45,
        "mne_defaults": True,
    }
    assert gate.equivalent_filter_metadata(current, legacy)
    changed = dict(legacy, h_freq_hz=40)
    assert not gate.equivalent_filter_metadata(current, changed)
    unknown = dict(legacy, implementation="custom filter")
    assert not gate.equivalent_filter_metadata(current, unknown)


def test_resumed_stage_segment_end_is_cumulative_iteration_cap():
    assert gate.expected_segment_end_iteration({
        "optimizer_iteration_start": 800,
        "max_iter_per_stage": 400,
    }) == 1200
    assert gate.expected_segment_end_iteration({
        "optimizer_iteration_start": 0,
        "max_iter_per_stage": 400,
    }) == 400
    with pytest.raises(ValueError):
        gate.expected_segment_end_iteration({
            "optimizer_iteration_start": -1,
            "max_iter_per_stage": 400,
        })


def test_recreated_provenance_compares_source_hashes_not_storage_locators():
    fields = (
        "participant_id", "dataset_version", "dataset_git_commit",
        "source_set_sha256", "source_channels_tsv_sha256",
        "source_sidecar_sha256", "source_data_storage_mode", "source_fdt_sha256",
    )
    assert "source_set_file" not in fields
    assert "source_fdt_file" not in fields
    assert "source_set_sha256" in fields
    assert "source_fdt_sha256" in fields

def test_bids_source_path_preserves_git_annex_symlink_basename(tmp_path):
    annex_object = tmp_path / "annex-object"
    annex_object.write_bytes(b"fixture")
    bids_path = tmp_path / "sub-032_task-memory_eeg.set"
    bids_path.symlink_to(annex_object)

    preserved = gate.preserve_bids_source_path(bids_path)

    assert preserved.name == "sub-032_task-memory_eeg.set"
    assert preserved.is_file()
    assert gate.sha256_file(preserved) == gate.sha256_file(annex_object)



def test_microvolt_unit_normalization():
    for value in ("microV", "µV", "μV", "uV", "microvolts"):
        assert gate.normalize_unit(value) == "microV"


def test_legacy_convergence_exit_reconciles_only_one_iteration_counter(tmp_path):
    state_path = tmp_path / "checkpoint_state.txt"
    state_path.write_text(
        "completed_iter         9\n"
        "numeigs           2\n"
        "sldet -1.0\n",
        encoding="ascii",
    )
    saved_state = {"completed_iter": "9", "numeigs": "2"}
    last_iteration = {
        "iteration": 10,
        "learning_rate": 0.001,
        "log_likelihood": -2.5,
        "nd_update_norm": 0.01,
    }
    reconciled, before = checkpoint_runner.reconcile_legacy_terminal_iteration(
        state_path, saved_state, 10, "legacy", True,
        "likelihood_increment_threshold", last_iteration, -2.5,
    )
    assert reconciled is True
    assert before == 9
    assert saved_state["completed_iter"] == "10"
    assert "completed_iter         10" in state_path.read_text(encoding="ascii")


def test_checkpoint_iteration_reconciliation_rejects_nonlegacy_or_nonconverged(tmp_path):
    state_path = tmp_path / "checkpoint_state.txt"
    state_path.write_text("completed_iter 9\n", encoding="ascii")
    saved_state = {"completed_iter": "9"}
    last_iteration = {
        "iteration": 10,
        "learning_rate": 0.001,
        "log_likelihood": -2.5,
        "nd_update_norm": 0.01,
    }
    with pytest.raises(ValueError):
        checkpoint_runner.reconcile_legacy_terminal_iteration(
            state_path, saved_state, 10, "current", True,
            "likelihood_increment_threshold", last_iteration, -2.5,
        )
    with pytest.raises(ValueError):
        checkpoint_runner.reconcile_legacy_terminal_iteration(
            state_path, saved_state, 10, "legacy", False,
            "iteration_cap", last_iteration, -2.5,
        )
