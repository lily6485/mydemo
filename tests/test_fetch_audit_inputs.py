import importlib.util
from pathlib import Path

import pandas as pd
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_audit_inputs.py"
_SPEC = importlib.util.spec_from_file_location("fetch_audit_inputs", _SCRIPT)
_FETCH = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FETCH)


def _make_tree(root):
    root.mkdir(exist_ok=True)
    pd.DataFrame({
        "participant_id": ["sub-001", "sub-002"],
        "EEG_excluded": ["no", "yes"],
    }).to_csv(root / "participants.tsv", sep="\t", index=False)
    (root / "sub-001" / "eeg").mkdir(parents=True)
    (root / "sub-001" / "beh").mkdir(parents=True)
    (root / "sub-002" / "eeg").mkdir(parents=True)
    (root / "sub-002" / "beh").mkdir(parents=True)
    for name in (
        "sub-001_task-memory_events.tsv",
        "sub-001_task-memory_events.json",
        "sub-001_task-memory_eeg.json",
    ):
        (root / "sub-001" / "eeg" / name).write_text("{}")
    (root / "sub-001" / "beh" / "sub-001_task-memory_beh.tsv").write_text("trial\n")
    (root / "sub-001" / "eeg" / "sub-001_task-memory_eeg.set").symlink_to(
        "annex-missing-payload"
    )
    return root


def test_audit_fetch_plan_excludes_source_excluded_subjects_and_raw_eeg(tmp_path):
    root = _make_tree(tmp_path / "ds003838")
    paths, subjects = _FETCH.build_audit_paths(root)

    assert set(subjects) == {"sub-001"}
    assert len(paths) == 4
    assert all(not path.endswith((".set", ".fdt")) for path in paths)
    assert "sub-002" not in " ".join(paths)
    assert (root / "sub-001" / "eeg" / "sub-001_task-memory_eeg.set").is_symlink()


def test_audit_fetch_plan_fails_if_a_small_required_file_is_missing(tmp_path):
    root = _make_tree(tmp_path / "ds003838")
    (root / "sub-001" / "beh" / "sub-001_task-memory_beh.tsv").unlink()
    with pytest.raises(FileNotFoundError, match="expected exactly one"):
        _FETCH.build_audit_paths(root)
