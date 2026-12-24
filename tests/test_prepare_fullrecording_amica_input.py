from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scripts import prepare_fullrecording_amica_input as prep


class FakeRaw:
    def __init__(self, names: list[str], n_samples: int = 100):
        self.ch_names = list(names)
        self.n_times = n_samples
        self.info = {"sfreq": 1000.0}
        self.closed = False
        self.data = np.arange(len(names) * n_samples, dtype=np.float64).reshape(
            len(names), n_samples
        ) / 1e6

    def pick(self, kind):
        assert kind == "eeg"
        return self

    def filter(self, **kwargs):
        assert kwargs["l_freq"] == 1.0 and kwargs["h_freq"] == 45.0
        return self

    def set_eeg_reference(self, **kwargs):
        assert kwargs["ref_channels"] == "average"
        return self

    def get_data(self, picks, start, stop, verbose):
        assert picks == "eeg"
        return self.data[:, start:stop]

    def close(self):
        self.closed = True


def make_source_tree(root: Path, participant: str = "sub-042"):
    eeg_dir = root / participant / "eeg"
    eeg_dir.mkdir(parents=True)
    set_file = eeg_dir / f"{participant}_task-memory_eeg.set"
    sidecar = eeg_dir / f"{participant}_task-memory_eeg.json"
    channels = eeg_dir / f"{participant}_task-memory_channels.tsv"
    set_file.write_bytes(b"synthetic-set-placeholder")
    sidecar.write_text(json.dumps({
        "EEGChannelCount": 63,
        "SamplingFrequency": 1000.0,
        "RecordingDuration": 0.1,
    }))
    with channels.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "type", "units"], delimiter="\t")
        writer.writeheader()
        for index in range(63):
            writer.writerow({"name": f"E{index:02d}", "type": "EEG", "units": "microV"})
    return set_file, sidecar, channels


def test_serializer_is_sample_interleaved_microvolts():
    data = np.asarray([[1e-6, 2e-6, 3e-6], [4e-6, 5e-6, 6e-6]])
    observed = prep.serialize_amica_fdt_chunk(data)
    expected = np.asarray(data * 1e6, dtype="<f4", order="F").ravel(order="F")
    np.testing.assert_array_equal(observed, expected)
    assert observed.tolist() == [1, 4, 2, 5, 3, 6]


def test_generic_preparer_reads_self_contained_set_and_emits_full_fdt(tmp_path, monkeypatch):
    participant = "sub-042"
    dataset_root = tmp_path / "ds003838"
    set_file, sidecar, channels = make_source_tree(dataset_root, participant)
    raw = FakeRaw([f"E{index:02d}" for index in range(63)], n_samples=100)
    monkeypatch.setattr(prep.mne.io, "read_raw_eeglab", lambda *a, **k: raw)
    monkeypatch.setattr(
        prep.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(args=a[0], returncode=0, stdout=prep.DATASET_COMMIT),
    )
    output = tmp_path / "derived" / participant
    metadata = prep.prepare(
        set_file, sidecar, channels, output, dataset_root,
        prep.DATASET_COMMIT, participant_id=participant,
    )
    fdt = output / "amica_preprocessed_input.fdt"
    assert fdt.stat().st_size == 63 * 100 * 4
    assert metadata["participant_id"] == participant
    assert metadata["n_samples"] == 100
    assert metadata["recording_duration_seconds"] == 0.1
    assert metadata["source_data_storage_mode"] == "eeglab_set_self_contained"
    assert metadata["source_set_file"] == f"{participant}_task-memory_eeg.set"
    assert metadata["source_fdt_file"] is None
    assert metadata["source_fdt_sha256"] is None
    assert metadata["amica_input_units"] == "microV"
    assert metadata["reference_channel_count"] == 63
    assert raw.closed is True


def test_generic_preparer_rejects_mismatched_channel_order(tmp_path, monkeypatch):
    participant = "sub-041"
    dataset_root = tmp_path / "ds003838"
    set_file, sidecar, channels = make_source_tree(dataset_root, participant)
    raw = FakeRaw([f"X{index:02d}" for index in range(63)], n_samples=100)
    monkeypatch.setattr(prep.mne.io, "read_raw_eeglab", lambda *a, **k: raw)
    monkeypatch.setattr(
        prep.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(args=a[0], returncode=0, stdout=prep.DATASET_COMMIT),
    )
    with pytest.raises(ValueError, match="channel order"):
        prep.prepare(
            set_file, sidecar, channels, tmp_path / "derived" / participant,
            dataset_root, prep.DATASET_COMMIT, participant_id=participant,
        )


def test_generic_preparer_infers_participant_and_rejects_nonpinned_snapshot(tmp_path, monkeypatch):
    participant = "sub-040"
    dataset_root = tmp_path / "ds003838"
    set_file, sidecar, channels = make_source_tree(dataset_root, participant)
    raw = FakeRaw([f"E{index:02d}" for index in range(63)], n_samples=100)
    monkeypatch.setattr(prep.mne.io, "read_raw_eeglab", lambda *a, **k: raw)
    monkeypatch.setattr(
        prep.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(args=a[0], returncode=0, stdout="wrong"),
    )
    with pytest.raises(ValueError, match="not pinned commit"):
        prep.prepare(
            set_file, sidecar, channels, tmp_path / "derived" / participant,
            dataset_root, prep.DATASET_COMMIT,
        )


def test_generic_preparer_accepts_git_annex_symlink_with_bids_filename(tmp_path, monkeypatch):
    participant = "sub-040"
    dataset_root = tmp_path / "ds003838"
    set_file, sidecar, channels = make_source_tree(dataset_root, participant)
    annex_object = (
        dataset_root / ".git" / "annex" / "objects" / "ab" / "cd" / "object-key" / "object-key.set"
    )
    annex_object.parent.mkdir(parents=True)
    annex_object.write_bytes(b"synthetic-annex-object")
    set_file.unlink()
    set_file.symlink_to(annex_object)

    raw = FakeRaw([f"E{index:02d}" for index in range(63)], n_samples=100)
    monkeypatch.setattr(prep.mne.io, "read_raw_eeglab", lambda *a, **k: raw)
    monkeypatch.setattr(
        prep.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(args=a[0], returncode=0, stdout=prep.DATASET_COMMIT),
    )
    output = tmp_path / "derived" / participant
    metadata = prep.prepare(
        set_file, sidecar, channels, output, dataset_root,
        prep.DATASET_COMMIT,
    )
    assert metadata["participant_id"] == participant
    assert metadata["source_set_file"] == f"{participant}_task-memory_eeg.set"
    assert metadata["source_data_storage_mode"] == "eeglab_set_self_contained"
    assert (output / "amica_preprocessed_input.fdt").stat().st_size == 63 * 100 * 4
    assert raw.closed is True


def test_generic_preparer_finds_external_fdt_via_original_bids_symlink(tmp_path, monkeypatch):
    participant = "sub-039"
    dataset_root = tmp_path / "ds003838"
    set_file, sidecar, channels = make_source_tree(dataset_root, participant)
    annex_dir = dataset_root / ".git" / "annex" / "objects" / "ef" / "gh" / "fdt-key"
    annex_dir.mkdir(parents=True)
    annex_fdt = annex_dir / "fdt-key.fdt"
    annex_fdt.write_bytes(b"synthetic-external-fdt")
    source_fdt = set_file.with_suffix(".fdt")
    source_fdt.symlink_to(annex_fdt)
    raw = FakeRaw([f"E{index:02d}" for index in range(63)], n_samples=100)
    monkeypatch.setattr(prep.mne.io, "read_raw_eeglab", lambda *a, **k: raw)
    monkeypatch.setattr(
        prep.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(args=a[0], returncode=0, stdout=prep.DATASET_COMMIT),
    )
    output = tmp_path / "derived" / participant
    metadata = prep.prepare(
        set_file, sidecar, channels, output, dataset_root,
        prep.DATASET_COMMIT, participant_id=participant,
    )
    assert metadata["source_set_file"] == f"{participant}_task-memory_eeg.set"
    assert metadata["source_data_storage_mode"] == "external_fdt"
    assert metadata["source_fdt_file"] == f"{participant}_task-memory_eeg.fdt"
    assert metadata["source_fdt_sha256"] is not None
    assert raw.closed is True
