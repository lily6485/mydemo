from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_amica_component_review_bundle import create_review_bundle
from scripts.prepare_fullrecording_amica_input import DATASET_COMMIT
from scripts.run_amica_binary_stage import AMICA_COMMIT


CHANNELS = [
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9",
    "CP5", "CP1", "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8",
    "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
    "F4", "F8", "Fp2", "AF7", "AF3", "AFz", "F1", "F5", "FT7", "FC3",
    "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz", "PO4",
    "PO8", "P6", "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT8",
    "F6", "AF8", "AF4", "F2",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_packet_inputs(root: Path, converged: bool = True):
    participant = "sub-033"
    n_channels, n_samples, sfreq, n_components = 63, 3000, 1000.0, 2
    fdt = root / "input.fdt"
    rng = np.random.default_rng(42)
    data = rng.standard_normal((n_channels, n_samples)).astype("<f4")
    np.asarray(data, dtype="<f4", order="F").ravel(order="F").tofile(fdt)

    amica = root / "amica"
    amica.mkdir()
    w = np.asarray([[1.2, 0.1], [0.2, 1.1]], dtype="<f8")
    sphere = np.eye(n_channels, dtype="<f8")
    mean = np.zeros(n_channels, dtype="<f8")
    w.ravel(order="F").tofile(amica / "W")
    sphere.ravel(order="F").tofile(amica / "S")
    mean.tofile(amica / "mean")

    channels_tsv = root / "channels.tsv"
    with channels_tsv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "type", "units"], delimiter="\t")
        writer.writeheader()
        for name in CHANNELS:
            writer.writerow({"name": name, "type": "EEG", "units": "microV"})
    prep = {
        "participant_id": participant,
        "dataset_git_commit": DATASET_COMMIT,
        "amica_input_sha256": sha256(fdt),
        "amica_input_bytes": fdt.stat().st_size,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "sampling_rate_hz": sfreq,
        "recording_duration_seconds": n_samples / sfreq,
        "channel_names": CHANNELS,
    }
    prep_path = root / "prep.json"
    prep_path.write_text(json.dumps(prep))
    summary = {
        "participant_id": participant,
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "amica_input_sha256": sha256(fdt),
        "full_recording": True,
        "convergence_criteria_met": converged,
        "technical_gate_a_complete": True,
        "fit_usable_for_component_review": True,
        "recording_duration_seconds": n_samples / sfreq,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "sampling_rate_hz": sfreq,
        "pcakeep": n_components,
    }
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary))
    return participant, fdt, channels_tsv, amica, prep_path, summary_path


def test_component_bundle_is_human_only_and_preserves_native_ids(tmp_path):
    participant, fdt, channels, amica, prep, summary = create_packet_inputs(tmp_path)
    output = tmp_path / "review"
    manifest = create_review_bundle(
        participant_id=participant,
        fdt=fdt,
        channels_tsv=channels,
        amica_dir=amica,
        summary_path=summary,
        prep_metadata_path=prep,
        output_dir=output,
    )
    assert manifest["status"] == "human_component_review_required_no_automatic_decisions"
    assert manifest["effective_components"] == 2
    assert manifest["automatic_component_decisions"] is False
    assert manifest["component_removal_performed"] is False
    assert (output / "component_review.pdf").stat().st_size > 1000
    with (output / "component_adjudication_template.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["native_component_id"] for row in rows] == ["1", "2"]
    assert all(row["decision"] == "" and row["action"] == "" for row in rows)
    assert (output / "review_packet_metadata.json").is_file()
    assert manifest["pdf_sha256"] == sha256(output / "component_review.pdf")


def test_component_bundle_refuses_nonconverged_fit(tmp_path):
    participant, fdt, channels, amica, prep, summary = create_packet_inputs(tmp_path, converged=False)
    with pytest.raises(ValueError, match="explicit convergence"):
        create_review_bundle(
            participant_id=participant,
            fdt=fdt,
            channels_tsv=channels,
            amica_dir=amica,
            summary_path=summary,
            prep_metadata_path=prep,
            output_dir=tmp_path / "review",
        )


def test_component_bundle_refuses_incomplete_technical_gate_a(tmp_path):
    participant, fdt, channels, amica, prep, summary = create_packet_inputs(tmp_path)
    summary_obj = json.loads(summary.read_text())
    summary_obj["technical_gate_a_complete"] = False
    summary.write_text(json.dumps(summary_obj))
    with pytest.raises(ValueError, match="Technical Gate A is incomplete"):
        create_review_bundle(
            participant_id=participant,
            fdt=fdt,
            channels_tsv=channels,
            amica_dir=amica,
            summary_path=summary,
            prep_metadata_path=prep,
            output_dir=tmp_path / "review",
        )


def test_component_bundle_refuses_cross_participant_input(tmp_path):
    participant, fdt, channels, amica, prep, summary = create_packet_inputs(tmp_path)
    summary_obj = json.loads(summary.read_text())
    summary_obj["participant_id"] = "sub-042"
    summary.write_text(json.dumps(summary_obj))
    with pytest.raises(ValueError, match="Participant IDs"):
        create_review_bundle(
            participant_id=participant,
            fdt=fdt,
            channels_tsv=channels,
            amica_dir=amica,
            summary_path=summary,
            prep_metadata_path=prep,
            output_dir=tmp_path / "review",
        )
