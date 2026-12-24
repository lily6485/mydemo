from pathlib import Path


def test_datalad_runner_is_seeded_and_records_provenance():
    source = Path("scripts/extract_subject_major_datalad.py").read_text()
    assert "random_state=args.seed" in source
    assert '"dataset_git_commit"' in source
    assert '"analysis_git_commit"' in source
    assert '"features_sha256"' in source
    assert 'run("datalad", "drop"' in source
    assert '"confirmatory_model_ready": False' in source
    assert '"status": "exploratory_partial_source_preprocessing_qc_measured_amica_manual_artifact_pending"' in source
    assert '"pyprep": version("pyprep")' in source
    assert '"scikit_learn": __import__("sklearn").__version__' in source


def test_eight_block_sensitivity_requires_explicit_flag():
    source = Path("scripts/extract_subject_major_datalad.py").read_text()
    assert "if n_blocks == 8:" in source
    assert "if args.include_eight_block:" in source
    assert '"eight_block_sensitivity_only"' in source


def test_runner_separates_template_cohort_from_processed_pilot_subjects():
    source = Path("scripts/extract_subject_major_datalad.py").read_text()
    assert "--process-participant-ids" in source
    assert "participant_ids_to_process=process_ids" in source
    assert '"processed_participant_ids"' in source
    workflow = Path(".github/workflows/subject-major-pilot.yml").read_text()
    assert "--process-participant-ids sub-032" in workflow
    assert "--n-splits 5" in workflow


def test_participant_major_preprocesses_once_and_reuses_epochs_across_folds():
    runner = Path("scripts/extract_subject_major_datalad.py").read_text()
    extractor = Path("scripts/extract_connectivity.py").read_text()
    assert 'read_raw_eeglab(set_path, preload=False' in runner
    assert "make_blockwise_preprocessed_epochs(" in runner
    assert "complete_block_summary(trials)" in runner
    assert "complete_block_summary(trial_table(item_rows))" in runner
    assert "compute_resting_qc(" in runner
    assert '"*_task-rest_eeg.set"' in runner
    assert "inspect_eeglab_matlab_fields(set_path)" in runner
    extractor = Path("scripts/extract_connectivity.py").read_text()
    assert "complete_block_summary(all_trials)" in extractor
    assert "from cogsci_network_stability.events import complete_block_summary" in extractor
    assert "prepared_epochs=prepared[\"epochs\"]" in runner
    assert 'raw.pick("eeg")' in extractor
    assert "epochs.pick(common_channels)" in extractor
    assert "epochs.reorder_channels(common_channels)" in extractor
    assert extractor.index("apply_average_reference(raw)") < extractor.index("apply_source_paper_csd(epochs)")
    assert extractor.rindex("apply_source_paper_csd(epochs)") < extractor.rindex("epochs.reorder_channels(common_channels)")
    assert "prepared_sfreq=prepared[\"sfreq\"]" in runner


def test_real_extractor_applies_average_reference_and_source_csd():
    source = Path("scripts/extract_connectivity.py").read_text()
    runner = Path("scripts/extract_subject_major_datalad.py").read_text()
    assert "apply_average_reference(raw)" in source
    assert "apply_source_paper_csd(epochs)" in source
    assert "source_preprocessing_parameters()" in runner
    assert "AMICA and manual component/residual-artifact decisions not reproduced" in runner


def test_blockwise_preprocessing_uses_source_epoch_then_nonoverlap_analysis_window():
    import numpy as np
    import pandas as pd
    import mne

    from cogsci_network_stability.eeg import make_blockwise_preprocessed_epochs

    sfreq = 100.0
    montage = mne.channels.make_standard_montage("colin27_1020")
    channels = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    info = mne.create_info(channels, sfreq, ch_types="eeg")
    raw = mne.io.RawArray(
        np.random.default_rng(42).standard_normal((len(channels), 36000)) * 1e-6,
        info,
        verbose="ERROR",
    )
    raw.set_montage(montage)

    rows = []
    trial_specs = (
        [("control", n) for n in (5, 9, 13) for _ in range(2)]
        + [("memory", n) for n in (5, 9, 13) for _ in range(4)]
    )
    sample = int(15 * sfreq)
    for condition, length in trial_specs:
        for position in range(1, length + 1):
            if condition == "memory":
                label = f"memory {position:02d}/{length:02d} correct: memorize digit 1"
            else:
                label = f"control {position:02d}/{length:02d}: listen to digit 1"
            rows.append({
                "onset": sample / sfreq,
                "sample": sample,
                "trial_type": label,
            })
            sample += int(2 * sfreq)
    events = pd.DataFrame(rows)

    epochs, qc = make_blockwise_preprocessed_epochs(
        raw, events, "sub-test", seed=7, blocks=[1],
        padding_seconds=10.0, source_epoch=(-1.5, 3.5),
        analysis_window=(0.1, 1.9),
    )
    assert len(epochs) == 60
    assert epochs.get_data().shape[1] == 8
    assert np.isclose(epochs.times[0], 0.1)
    assert np.isclose(epochs.times[-1], 1.9)
    assert epochs.metadata["condition"].value_counts().to_dict() == {
        "memory": 30, "control": 30
    }
    assert qc[1]["n_selected_events"] == 60
    assert qc[1]["n_retained_epochs"] == 60
    raw.close()


def test_rest_qc_covariates_are_passed_into_feature_extraction():
    runner = Path("scripts/extract_subject_major_datalad.py").read_text()
    extractor = Path("scripts/extract_connectivity.py").read_text()
    assert 'bad_channel_count=prepared["qc"]["bad_channel_count"]' in runner
    assert 'resting_signal_quality=prepared["qc"]["resting_signal_quality"]' in runner
    assert '"bad_channel_count": (' in extractor
    assert '"resting_signal_quality": (' in extractor


def test_eeglab_hdf5_inspector_finds_root_level_ica_and_rejection_fields(tmp_path):
    import importlib.util
    import sys

    import h5py
    import numpy as np

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    spec = importlib.util.spec_from_file_location(
        "extract_subject_major_datalad", scripts_dir / "extract_subject_major_datalad.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    set_path = tmp_path / "synthetic.set"
    with h5py.File(set_path, "w") as handle:
        handle.create_dataset("data", data=np.zeros((8, 100)))
        handle.create_dataset("icaweights", data=np.ones((3, 8)))
        handle.create_dataset("icasphere", data=np.eye(8))
        reject = handle.create_group("reject")
        reject.create_dataset("rejmanual", data=np.zeros((1, 12)))

    summary = module.inspect_eeglab_matlab_fields(set_path)
    assert "icaweights" in summary["ica_or_rejection_fields"]
    assert "icasphere" in summary["ica_or_rejection_fields"]
    assert "reject/rejmanual" in summary["ica_or_rejection_fields"]
    assert summary["eeg_field_shapes"]["icaweights"] == [3, 8]
    assert summary["eeg_field_shapes"]["reject/rejmanual"] == [1, 12]


def test_rest_recording_preflight_checks_annex_pointer_without_getting_payload(tmp_path):
    import importlib.util
    import sys
    import json

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    spec = importlib.util.spec_from_file_location(
        "extract_subject_major_datalad", scripts_dir / "extract_subject_major_datalad.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    eeg_dir = tmp_path / "sub-001" / "eeg"
    eeg_dir.mkdir(parents=True)
    (eeg_dir / "sub-001_task-rest_eeg.set").symlink_to(tmp_path / "annex-content-not-downloaded.set")
    sidecar = {
        "RecordingDuration": 227.081,
        "SamplingFrequency": 1000,
        "PowerLineFrequency": 50,
    }
    (eeg_dir / "sub-001_task-rest_eeg.json").write_text(json.dumps(sidecar))
    result = module.audit_rest_recording(eeg_dir, tmp_path)
    assert result["rest_eeg_available"] == "true"
    assert result["resting_duration_seconds"] == "227.081"
    assert result["resting_sampling_frequency_hz"] == "1000"
    assert result["resting_power_line_frequency_hz"] == "50"
