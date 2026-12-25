from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.apply_reviewed_amica_components import (
    AMICA_COMMIT,
    DATASET_COMMIT,
    apply_reviewed_components,
)

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_review(path: Path, actions=None):
    rows = actions or [
        {
            "participant_id": "sub-033", "native_component_id": 1,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "clearly ocular", "action": "remove",
            "spatial_map_evidence": "frontal bilateral map",
            "spectrum_evidence": "broad ocular spectrum",
            "timecourse_evidence": "blink-locked bursts", "notes": "human decision",
        },
        {
            "participant_id": "sub-033", "native_component_id": 2,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "retain as EEG-like or other", "action": "retain",
            "spatial_map_evidence": "distributed map",
            "spectrum_evidence": "physiological rhythm",
            "timecourse_evidence": "ongoing activity", "notes": "human decision",
        },
    ]
    fields = [
        "participant_id", "native_component_id", "reviewer", "review_date",
        "decision", "action", "spatial_map_evidence", "spectrum_evidence",
        "timecourse_evidence", "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def create_inputs(tmp_path: Path, converged=True):
    n_channels, n_samples = 2, 7
    values = np.asarray([
        [1.0, 2.0, -1.0, 4.0, 5.0, 0.5, 2.5],
        [4.0, -2.0, 3.0, 1.0, 0.0, 5.0, -3.0],
    ], dtype="<f4")
    input_fdt = tmp_path / "input.fdt"
    values.ravel(order="F").tofile(input_fdt)

    amica_dir = tmp_path / "amica"
    amica_dir.mkdir()
    np.eye(2, dtype="<f8").ravel(order="F").tofile(amica_dir / "W")
    np.eye(2, dtype="<f8").ravel(order="F").tofile(amica_dir / "S")
    np.zeros(2, dtype="<f8").tofile(amica_dir / "mean")

    prep = {
        "participant_id": "sub-033",
        "dataset_git_commit": DATASET_COMMIT,
        "amica_input_sha256": sha(input_fdt),
        "amica_input_bytes": input_fdt.stat().st_size,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "sampling_rate_hz": 1000.0,
        "amica_input_units": "microV",
        "reference": "average EEG reference",
    }
    prep_path = tmp_path / "prep.json"
    prep_path.write_text(json.dumps(prep))
    summary = {
        "participant_id": "sub-033",
        "dataset_git_commit": DATASET_COMMIT,
        "upstream_amica_commit": AMICA_COMMIT,
        "full_recording": True,
        "convergence_criteria_met": converged,
        "technical_gate_a_complete": True,
        "fit_usable_for_component_review": True,
        "amica_input_sha256": sha(input_fdt),
        "n_channels": n_channels,
        "n_samples": n_samples,
        "sampling_rate_hz": 1000.0,
        "pcakeep": 2,
    }
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary))
    review = tmp_path / "review.csv"
    write_review(review)
    return input_fdt, prep_path, summary_path, amica_dir, review, values


def test_applies_only_human_removed_component_in_streamed_chunks(tmp_path):
    input_fdt, prep, summary, amica, review, original = create_inputs(tmp_path)
    output = tmp_path / "cleaned.fdt"
    manifest = apply_reviewed_components(
        input_fdt=input_fdt, prep_json=prep, summary_json=summary,
        amica_dir=amica, adjudication_csv=review, output_fdt=output,
        chunk_samples=3,
    )
    cleaned = np.fromfile(output, dtype="<f4").reshape(original.shape, order="F")
    np.testing.assert_allclose(cleaned[0], 0.0, atol=1e-7)
    np.testing.assert_allclose(cleaned[1], original[1], atol=1e-7)
    assert manifest["removed_native_component_ids"] == [1]
    assert manifest["retained_native_component_ids"] == [2]
    assert manifest["automatic_component_removal"] is False
    assert manifest["residual_epoch_review_complete"] is False
    assert manifest["output_bytes"] == output.stat().st_size
    assert manifest["output_cleaned_fdt_sha256"] == sha(output)


def test_refuses_nonconverged_amica(tmp_path):
    input_fdt, prep, summary, amica, review, _ = create_inputs(tmp_path, converged=False)
    with pytest.raises(ValueError, match="explicit convergence"):
        apply_reviewed_components(
            input_fdt=input_fdt, prep_json=prep, summary_json=summary,
            amica_dir=amica, adjudication_csv=review,
            output_fdt=tmp_path / "cleaned.fdt",
        )


def test_refuses_incomplete_technical_gate_a(tmp_path):
    input_fdt, prep, summary, amica, review, _ = create_inputs(tmp_path)
    summary_obj = json.loads(summary.read_text())
    summary_obj["technical_gate_a_complete"] = False
    summary.write_text(json.dumps(summary_obj))
    with pytest.raises(ValueError, match="Technical Gate A is incomplete"):
        apply_reviewed_components(
            input_fdt=input_fdt, prep_json=prep, summary_json=summary,
            amica_dir=amica, adjudication_csv=review,
            output_fdt=tmp_path / "cleaned.fdt",
        )


def test_refuses_unreviewed_or_deferred_component(tmp_path):
    input_fdt, prep, summary, amica, review, _ = create_inputs(tmp_path)
    rows = [
        {
            "participant_id": "sub-033", "native_component_id": 1,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "uncertain", "action": "defer",
            "spatial_map_evidence": "unclear", "spectrum_evidence": "",
            "timecourse_evidence": "", "notes": "needs second review",
        },
        {
            "participant_id": "sub-033", "native_component_id": 2,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "retain as EEG-like or other", "action": "retain",
            "spatial_map_evidence": "distributed", "spectrum_evidence": "rhythmic",
            "timecourse_evidence": "ongoing", "notes": "retain",
        },
    ]
    write_review(review, rows)
    with pytest.raises(ValueError, match="action must be remove or retain"):
        apply_reviewed_components(
            input_fdt=input_fdt, prep_json=prep, summary_json=summary,
            amica_dir=amica, adjudication_csv=review,
            output_fdt=tmp_path / "cleaned.fdt",
        )


def test_refuses_removal_outside_source_criterion(tmp_path):
    input_fdt, prep, summary, amica, review, _ = create_inputs(tmp_path)
    rows = [
        {
            "participant_id": "sub-033", "native_component_id": 1,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "high kurtosis", "action": "remove",
            "spatial_map_evidence": "one channel", "spectrum_evidence": "high kurtosis",
            "timecourse_evidence": "bursts", "notes": "not a source criterion",
        },
        {
            "participant_id": "sub-033", "native_component_id": 2,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "retain as EEG-like or other", "action": "retain",
            "spatial_map_evidence": "distributed", "spectrum_evidence": "rhythmic",
            "timecourse_evidence": "ongoing", "notes": "retain",
        },
    ]
    write_review(review, rows)
    with pytest.raises(ValueError, match="removal is allowed only"):
        apply_reviewed_components(
            input_fdt=input_fdt, prep_json=prep, summary_json=summary,
            amica_dir=amica, adjudication_csv=review,
            output_fdt=tmp_path / "cleaned.fdt",
        )


def test_refuses_missing_component_decision(tmp_path):
    input_fdt, prep, summary, amica, review, _ = create_inputs(tmp_path)
    write_review(review, [
        {
            "participant_id": "sub-033", "native_component_id": 1,
            "reviewer": "reviewer-A", "review_date": "2026-12-24",
            "decision": "clearly ocular", "action": "remove",
            "spatial_map_evidence": "frontal", "spectrum_evidence": "broad",
            "timecourse_evidence": "blink", "notes": "remove",
        }
    ])
    with pytest.raises(ValueError, match="must cover native IDs"):
        apply_reviewed_components(
            input_fdt=input_fdt, prep_json=prep, summary_json=summary,
            amica_dir=amica, adjudication_csv=review,
            output_fdt=tmp_path / "cleaned.fdt",
        )
