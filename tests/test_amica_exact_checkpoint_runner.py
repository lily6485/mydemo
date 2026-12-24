from pathlib import Path

import pytest

from scripts import run_amica_exact_checkpoint_stage as exact


def test_fresh_stage_uses_global_iteration_budget_and_checkpoint_cadence(tmp_path):
    fdt = tmp_path / "input.fdt"
    output = tmp_path / "stage-000100"
    fdt.touch()
    output.mkdir()
    text = exact.build_parameters(
        fdt=fdt,
        outdir=output,
        participant_id="sub-033",
        n_samples=8446880,
        segment_end=100,
        max_total_iter=10000,
        threads=2,
        checkpoint=None,
        state=None,
    )
    assert "max_iter 10000" in text
    assert "segment_end_iter 100" in text
    assert "writestep 100" in text
    assert "load_A 0" in text
    assert "load_comp_list 0" in text
    assert "load_sphere 0" in text
    assert "resume_iter " not in text
    assert "load_W " not in text


def test_resume_stage_restores_all_optimizer_coordinates_and_model_loaders(tmp_path):
    fdt = tmp_path / "input.fdt"
    output = tmp_path / "stage-000200"
    checkpoint = tmp_path / "checkpoint"
    fdt.touch()
    output.mkdir()
    checkpoint.mkdir()
    state = {
        "completed_iter": "100",
        "numeigs": "62",
        "sldet": "1.2345000000000000E+02",
        "numrej": "7",
        "numdecs": "2",
        "numincs": "1",
        "numrestarts": "0",
        "lrate": "1.0000000000000000E-03",
        "lrate0": "1.0000000000000000E-02",
        "rholrate": "5.0000000000000000E-02",
        "rholrate0": "5.0000000000000000E-02",
        "newtrate": "1.0000000000000000E+00",
    }
    text = exact.build_parameters(
        fdt=fdt,
        outdir=output,
        participant_id="sub-033",
        n_samples=8446880,
        segment_end=200,
        max_total_iter=10000,
        threads=2,
        checkpoint=checkpoint,
        state=state,
    )
    for line in (
        "max_iter 10000",
        "segment_end_iter 200",
        "resume_iter 100",
        "resume_numeigs 62",
        "resume_numrej 7",
        "resume_numdecs 2",
        "resume_numincs 1",
        "resume_numrestarts 0",
        "resume_lrate 1.0000000000000000E-03",
        "load_A 1",
        "load_c 1",
        "load_gm 1",
        "load_alpha 1",
        "load_mu 1",
        "load_beta 1",
        "load_rho 1",
        "load_comp_list 1",
        "load_mean 1",
        "load_sphere 1",
    ):
        assert line in text
    assert "indir " in text
    assert "load_W " not in text


def test_parameter_builder_rejects_paths_with_spaces(tmp_path):
    fdt = tmp_path / "has space.fdt"
    output = tmp_path / "stage"
    fdt.touch()
    output.mkdir()
    with pytest.raises(ValueError, match="spaces"):
        exact.build_parameters(
            fdt=fdt,
            outdir=output,
            participant_id="sub-033",
            n_samples=8446880,
            segment_end=100,
            max_total_iter=10000,
            threads=2,
            checkpoint=None,
            state=None,
        )
