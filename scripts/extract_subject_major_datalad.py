#!/usr/bin/env python3
"""Low-disk participant-major extraction from pinned OpenNeuro ds003838.

Small BIDS metadata are fetched as a batch to fit outer-fold channel and
sensor-geometry templates. Each selected participant's behavior/events/EEG
files are fetched once; the EEGLAB reader remains lazy so each fold loads only
its selected channels. Annex-backed raw files are dropped after all folds.
This remains exploratory until the source preprocessing and QC gates pass.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import platform
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cogsci_network_stability.behavior import read_behavior_tsv
from cogsci_network_stability.events import (
    complete_block_summary, item_metadata, trial_table, validate_event_codebook,
)
from cogsci_network_stability.rest_qc import compute_resting_qc
from cogsci_network_stability.splits import block_split_manifest, validate_block_design
from cogsci_network_stability.preprocessing import source_preprocessing_parameters
from cogsci_network_stability.fold_local_subject_major import run_subject_major_fold_extraction
from extract_connectivity import one_file, process_subject


def run(*args: str, cwd: Path) -> str:
    result = subprocess.run(
        list(args), cwd=cwd, check=True, text=True, capture_output=True
    )
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annex_key(path: Path, root: Path) -> str:
    try:
        return run("git", "annex", "lookupkey", str(path.relative_to(root)), cwd=root)
    except (subprocess.CalledProcessError, ValueError):
        return "unavailable"


def audit_rest_recording(eeg_dir: Path, root: Path) -> dict[str, str]:
    """Verify the BIDS rest file pointer and read its lightweight sidecar."""
    rest_set = one_file(eeg_dir, "*_task-rest_eeg.set")
    rest_json = one_file(eeg_dir, "*_task-rest_eeg.json")
    if not (rest_set.is_file() or rest_set.is_symlink()):
        raise FileNotFoundError(f"Rest EEG file pointer is missing: {rest_set}")
    metadata = json.loads(rest_json.read_text(encoding="utf-8"))
    return {
        "rest_eeg_available": "true",
        "rest_eeg_relpath": str(rest_set.relative_to(root)),
        "rest_eeg_sidecar_sha256": sha256(rest_json),
        "resting_duration_seconds": str(metadata.get("RecordingDuration", "unknown")),
        "resting_sampling_frequency_hz": str(metadata.get("SamplingFrequency", "unknown")),
        "resting_power_line_frequency_hz": str(metadata.get("PowerLineFrequency", "unknown")),
    }



def inspect_eeglab_matlab_fields(path: Path) -> dict[str, object]:
    """Inspect EEGLAB .set HDF5 fields, including MATLAB-v7.3 root structs."""
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            root_keys = sorted(str(x) for x in handle.keys())
            eeg_obj = handle.get("EEG")
            container = eeg_obj if isinstance(eeg_obj, h5py.Group) else handle
            fields = sorted(str(x) for x in container.keys())
            shapes: dict[str, list[int]] = {}
            nested_fields: dict[str, list[str]] = {}
            for name in fields:
                obj = container[name]
                if isinstance(obj, h5py.Dataset):
                    shapes[name] = list(obj.shape)
                elif isinstance(obj, h5py.Group):
                    child_names = sorted(str(x) for x in obj.keys())
                    nested_fields[name] = child_names
                    for child in child_names:
                        child_obj = obj[child]
                        if isinstance(child_obj, h5py.Dataset):
                            shapes[f"{name}/{child}"] = list(child_obj.shape)
            tokens = ("ica", "reject", "amica")
            ica_fields = [
                name for name in fields
                if any(token in name.lower() for token in tokens)
            ]
            for group_name, child_names in nested_fields.items():
                if any(token in group_name.lower() for token in tokens):
                    ica_fields.extend(f"{group_name}/{name}" for name in child_names)
                else:
                    ica_fields.extend(
                        f"{group_name}/{name}"
                        for name in child_names
                        if any(token in name.lower() for token in tokens)
                    )
            return {
                "format": "HDF5/MATLAB-v7.3",
                "root_keys": root_keys,
                "eeg_fields": fields,
                "eeg_field_shapes": shapes,
                "nested_fields": nested_fields,
                "ica_or_rejection_fields": sorted(ica_fields),
            }
    except Exception as exc:
        return {"format": "unreadable_by_h5py", "inspection_error": str(exc)}

def read_eeg_channels(path: Path) -> list[str]:
    table = pd.read_csv(path, sep="\t", dtype=str)
    if "name" not in table:
        raise ValueError(f"{path}: channels.tsv has no name column")
    if "type" in table:
        names = table.loc[table.type.str.upper() == "EEG", "name"].dropna().astype(str).tolist()
    else:
        names = table.name.dropna().astype(str).tolist()
    if not names or len(names) != len(set(names)):
        raise ValueError(f"{path}: invalid EEG channel inventory")
    return names


def read_electrode_geometry(electrodes_path: Path, coordsystem_path: Path):
    system = json.loads(coordsystem_path.read_text(encoding="utf-8"))
    coordinate_system = system.get("EEGCoordinateSystem")
    coordinate_units = system.get("EEGCoordinateUnits")
    if not coordinate_system or not coordinate_units:
        raise ValueError(f"{coordsystem_path}: missing EEGCoordinateSystem/EEGCoordinateUnits")
    table = pd.read_csv(electrodes_path, sep="\t")
    required = {"name", "x", "y", "z"}
    if not required.issubset(table.columns):
        raise ValueError(f"{electrodes_path}: expected columns {sorted(required)}")
    table = table.dropna(subset=["name", "x", "y", "z"])
    positions = {
        str(row.name): [float(row.x), float(row.y), float(row.z)]
        for row in table.itertuples(index=False)
    }
    if not positions:
        raise ValueError(f"{electrodes_path}: no complete electrode coordinates")
    return positions, str(coordinate_system), str(coordinate_units)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--participant-ids", nargs="*", default=None,
                        help="Restrict the metadata/template cohort (development use only).")
    parser.add_argument("--process-participant-ids", nargs="*", default=None,
                        help="Process only these subjects while fitting templates on the full eligible cohort.")
    parser.add_argument("--max-participants", type=int, default=None,
                        help="Limit the template cohort for plumbing smoke tests only.")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-channels", type=int, default=8)
    parser.add_argument("--min-common-epochs", type=int, required=True,
                        help="Development-only threshold; not frozen in the research plan.")
    parser.add_argument("--seed", type=int, default=20271223)
    parser.add_argument("--include-eight-block", action="store_true")
    parser.add_argument("--allow-raw-provisional", action="store_true")
    args = parser.parse_args()
    if not args.allow_raw_provisional:
        parser.error(
            "This exploratory runner performs average reference, spherical-spline CSD, "
            "and candidate resting QC, but AMICA and manual component/residual-artifact "
            "review are not reproduced and QC definitions are not frozen."
        )

    root = args.bids_root.resolve()
    description = json.loads((root / "dataset_description.json").read_text())
    participants = pd.read_csv(root / "participants.tsv", sep="\t", dtype=str)
    required_participant_columns = {"participant_id", "EEG_excluded"}
    if not required_participant_columns.issubset(participants.columns):
        raise ValueError(f"participants.tsv must contain {sorted(required_participant_columns)}")
    candidate_ids = participants.loc[
        participants.EEG_excluded.fillna("").str.lower() != "yes", "participant_id"
    ].astype(str).tolist()
    if args.participant_ids:
        unknown = set(args.participant_ids) - set(candidate_ids)
        if unknown:
            raise ValueError(f"Requested participants are not EEG-eligible: {sorted(unknown)}")
        candidate_ids = list(args.participant_ids)

    snapshot = run("git", "describe", "--tags", "--exact-match", cwd=root)
    if snapshot != "1.0.6":
        raise ValueError(f"Expected checked-out OpenNeuro snapshot 1.0.6, found {snapshot!r}")

    inventories: dict[str, list[str]] = {}
    electrode_positions: dict[str, dict[str, list[float]]] = {}
    coordinate_systems: dict[str, str] = {}
    coordinate_units: dict[str, str] = {}
    deferred: list[dict[str, str]] = []
    eligible: list[str] = []
    metadata_provenance: dict[str, dict[str, str]] = {}
    event_dictionary_payload: dict[str, object] | None = None
    event_dictionary_signature: str | None = None
    metadata_files: dict[str, tuple[Path, Path, Path, Path, Path, Path, Path]] = {}
    metadata_relpaths: list[str] = []

    for pid in candidate_ids:
        eeg_dir = root / pid / "eeg"
        channels_path = one_file(eeg_dir, "*_task-memory_channels.tsv")
        events_path = one_file(eeg_dir, "*_task-memory_events.tsv")
        events_json_path = one_file(eeg_dir, "*_task-memory_events.json")
        electrodes_path = one_file(eeg_dir, "*_task-memory_electrodes.tsv")
        coordsystem_path = one_file(eeg_dir, "*_task-memory_coordsystem.json")
        rest_set_path = one_file(eeg_dir, "*_task-rest_eeg.set")
        rest_json_path = one_file(eeg_dir, "*_task-rest_eeg.json")
        metadata_files[pid] = (
            channels_path, events_path, events_json_path, electrodes_path,
            coordsystem_path, rest_set_path, rest_json_path,
        )
        metadata_relpaths.extend(
            str(path.relative_to(root))
            for path in (channels_path, events_path, events_json_path, electrodes_path, coordsystem_path, rest_json_path)
        )

    # Fetch lightweight BIDS metadata in one transaction. Keep these small
    # files locally; only large annex-backed raw recordings are dropped.
    run("datalad", "get", *metadata_relpaths, cwd=root)
    for pid, (channels_path, events_path, events_json_path, electrodes_path, coordsystem_path, rest_set_path, rest_json_path) in metadata_files.items():
        inventories[pid] = read_eeg_channels(channels_path)
        events = pd.read_csv(events_path, sep="\t")
        events_sidecar = json.loads(events_json_path.read_text(encoding="utf-8"))
        event_mapping = validate_event_codebook(events, events_sidecar)
        code_levels = events_sidecar.get("value", {}).get("Levels", {}) or {}
        signature = json.dumps(code_levels, sort_keys=True, ensure_ascii=False)
        if event_dictionary_signature is None:
            event_dictionary_signature = signature
            event_dictionary_payload = {
                "description": "BIDS task-memory events sidecar and validated raw trigger-code crosswalk",
                "dataset_snapshot": snapshot,
                "source_file_pattern": "sub-*/eeg/sub-*_task-memory_events.json",
                "event_columns": events_sidecar,
                "trigger_code_to_trial_type": {
                    str(key).removeprefix("x"): str(value)
                    for key, value in code_levels.items()
                },
                "parsed_observed_mapping": event_mapping,
                "validated_participant": pid,
            }
        elif signature != event_dictionary_signature:
            raise ValueError(f"{pid}: memory events trigger codebook differs from the cohort codebook")
        items = item_metadata(events, pid)
        trials = trial_table(items)
        block_summary = complete_block_summary(trials)
        n_blocks = int(block_summary["n_complete_blocks"])
        complete_trials = trials.loc[trials.block <= n_blocks]
        design_qc = validate_block_design(complete_trials)
        positions, coordinate_system, coordinate_unit = read_electrode_geometry(
            electrodes_path, coordsystem_path
        )
        electrode_positions[pid] = positions
        coordinate_systems[pid] = coordinate_system
        coordinate_units[pid] = coordinate_unit
        metadata_provenance[pid] = {
            "channels_sha256": sha256(channels_path),
            "events_sha256": sha256(events_path),
            "events_json_sha256": sha256(events_json_path),
            "event_codebook_entries": str(len(code_levels)),
            "electrodes_sha256": sha256(electrodes_path),
            "coordsystem_sha256": sha256(coordsystem_path),
            "n_blocks": str(n_blocks),
            **{key: str(value) for key, value in block_summary.items()},
            "block_design_valid": str(design_qc["valid"]),
            "coordinate_system": coordinate_system,
            "coordinate_units": coordinate_unit,
            **audit_rest_recording(eeg_dir, root),
        }
        if not design_qc["valid"]:
            deferred.append({
                "participant_id": pid,
                "reason": f"complete_block_design_invalid:{design_qc['errors']}",
            })
        elif n_blocks == 8:
            if args.include_eight_block:
                eligible.append(pid)
            else:
                deferred.append({"participant_id": pid, "reason": "eight_block_sensitivity_only"})
        elif n_blocks == 9:
            eligible.append(pid)
        else:
            deferred.append({
                "participant_id": pid,
                "reason": f"unsupported_block_count_{n_blocks}_not_in_predeclared_8_or_9",
            })

    cohort_ids = eligible
    if args.max_participants is not None:
        if args.max_participants < args.n_splits:
            raise ValueError("--max-participants must be >= --n-splits")
        cohort_ids = cohort_ids[:args.max_participants]
    if len(cohort_ids) < args.n_splits:
        raise ValueError("Too few eligible participants after applying cohort filters")

    process_ids = args.process_participant_ids or cohort_ids
    unknown_process_ids = set(process_ids) - set(cohort_ids)
    if unknown_process_ids or len(process_ids) != len(set(process_ids)):
        raise ValueError(f"Invalid --process-participant-ids: {sorted(unknown_process_ids)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if event_dictionary_payload is None:
        raise RuntimeError("No BIDS event dictionary was validated")
    event_dictionary_path = args.out_dir / "event_dictionary.json"
    event_dictionary_path.write_text(
        json.dumps(event_dictionary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    participant_provenance: dict[str, dict[str, object]] = {}

    @contextmanager
    def open_participant(pid: str):
        eeg_dir, beh_dir = root / pid / "eeg", root / pid / "beh"
        events_path = one_file(eeg_dir, "*_task-memory_events.tsv")
        behavior_path = one_file(beh_dir, "*_task-memory_beh.tsv")
        set_path = one_file(eeg_dir, "*_task-memory_eeg.set")
        rest_path = one_file(eeg_dir, "*_task-rest_eeg.set")
        # events.tsv was fetched with cohort metadata. Behavior, task EEG, and
        # independent resting EEG are retrieved once for this participant.
        rel = [
            str(behavior_path.relative_to(root)),
            str(set_path.relative_to(root)),
            str(rest_path.relative_to(root)),
        ]
        keys = {
            "behavior_annex_key": annex_key(behavior_path, root),
            "eeg_annex_key": annex_key(set_path, root),
            "rest_annex_key": annex_key(rest_path, root),
        }
        run("datalad", "get", *rel, cwd=root)
        raw = None
        rest_raw = None
        epochs = None
        rest_qc = None
        try:
            import mne
            from cogsci_network_stability.eeg import make_blockwise_preprocessed_epochs

            events = pd.read_csv(events_path, sep="\t")
            behavior = read_behavior_tsv(behavior_path)
            item_rows = item_metadata(events, pid)
            block_summary = complete_block_summary(trial_table(item_rows))
            n_blocks = int(block_summary["n_complete_blocks"])
            if n_blocks not in (8, 9):
                raise ValueError(f"{pid}: expected 8 or 9 blocks, found {n_blocks}")

            # Keep the EEGLAB reader lazy and materialize only one padded block
            # at a time. This avoids loading the multi-GB continuous recording
            # into RAM (or a full-size decoded memmap) on hosted runners.
            raw = mne.io.read_raw_eeglab(set_path, preload=False, verbose="ERROR")
            if not abs(float(raw.info["sfreq"]) - 1000.0) < 1e-8:
                raise ValueError(f"{pid}: expected 1000 Hz, found {raw.info['sfreq']}")
            raw.pick("eeg")
            participant_provenance[pid] = {
                **keys,
                "complete_block_summary": block_summary,
                "eeglab_matlab_metadata": inspect_eeglab_matlab_fields(set_path),
                "eeg_file_bytes": set_path.stat().st_size,
                "sampling_rate_hz": float(raw.info["sfreq"]),
                "n_channels": len(raw.ch_names),
                "n_samples": int(raw.n_times),
                "preprocessing_scope": "padded_blockwise_full_EEG_filter_average_reference_CSD_once_per_participant",
                "source_epoch_seconds": [-1.5, 3.5],
                "connectivity_window_seconds": [0.1, 1.9],
            }
            epochs, block_preprocessing_qc = make_blockwise_preprocessed_epochs(
                raw,
                events,
                pid,
                seed=args.seed,
                blocks=list(range(1, n_blocks + 1)),
                padding_seconds=10.0,
                source_epoch=(-1.5, 3.5),
                analysis_window=(0.1, 1.9),
            )
            participant_provenance[pid]["n_prepared_epochs"] = len(epochs)
            participant_provenance[pid]["block_preprocessing_qc"] = block_preprocessing_qc
            raw.close()
            raw = None
            gc.collect()

            rest_raw = mne.io.read_raw_eeglab(rest_path, preload=False, verbose="ERROR")
            if not abs(float(rest_raw.info["sfreq"]) - 1000.0) < 1e-8:
                raise ValueError(f"{pid}: resting recording expected 1000 Hz, found {rest_raw.info['sfreq']}")
            rest_raw.pick("eeg")
            rest_qc = compute_resting_qc(
                rest_raw, random_state=args.seed, run_ransac=True
            )
            rest_raw.close()
            rest_raw = None
            participant_provenance[pid]["resting_qc"] = rest_qc
            gc.collect()
            yield {
                "epochs": epochs,
                "sfreq": 1000.0,
                "events": events,
                "behavior": behavior,
                "qc": rest_qc,
            }
            epochs = None
            gc.collect()
        finally:
            if raw is not None:
                raw.close()
                del raw
            if rest_raw is not None:
                rest_raw.close()
                del rest_raw
            epochs = None
            gc.collect()
            run("datalad", "drop", *rel, cwd=root)

    def extract(pid: str, prepared: dict, channels: tuple[str, ...], fold_id: int) -> pd.DataFrame:
        fold_dir = args.out_dir / f"outer-fold-{fold_id:02d}" / "block_networks"
        rows = process_subject(
            root, pid, list(channels), fold_dir, args.seed,
            args.min_common_epochs, (4.0, 7.0), (1.0, 45.0),
            events_table=prepared["events"],
            behavior_table=prepared["behavior"],
            prepared_epochs=prepared["epochs"],
            prepared_sfreq=prepared["sfreq"],
            bad_channel_count=prepared["qc"]["bad_channel_count"],
            resting_signal_quality=prepared["qc"]["resting_signal_quality"],
        )
        gc.collect()
        frame = pd.DataFrame(rows)
        frame["spatial_template_scope"] = (
            "outer_training_fold_median_electrode_coordinates"
        )
        frame["status"] = (
            "exploratory_partial_source_preprocessing_qc_measured_amica_manual_artifact_pending"
        )
        return frame

    folds = run_subject_major_fold_extraction(
        cohort_ids, inventories, open_participant, extract,
        n_splits=args.n_splits, min_channels=args.min_channels,
        random_state=args.seed, participant_ids_to_process=process_ids,
        electrode_positions=electrode_positions,
        coordinate_systems=coordinate_systems,
        coordinate_units=coordinate_units,
    )

    fold_manifest = []
    for fold in folds:
        folder = args.out_dir / f"outer-fold-{fold.fold_id:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        feature_path = folder / "fold_features.csv"
        fold.features.to_csv(feature_path, index=False)
        spatial_path = folder / "spatial_template.json"
        if fold.spatial_template is None:
            raise RuntimeError(f"Fold {fold.fold_id}: spatial template was not fitted")
        spatial_path.write_text(
            json.dumps(fold.spatial_template.to_dict(), indent=2),
            encoding="utf-8",
        )
        network_files = sorted((folder / "block_networks").glob("*.npz"))
        fold_manifest.append({
            "fold_id": fold.fold_id,
            "training_participants": list(fold.training_participants),
            "heldout_participants": list(fold.heldout_participants),
            "processed_participants": list(process_ids),
            "channels": list(fold.template.channels),
            "edge_count": len(fold.template.edge_pairs),
            "edge_order": [list(edge) for edge in fold.template.edge_pairs],
            "spatial_template_file": str(spatial_path.relative_to(args.out_dir)),
            "spatial_template_sha256": sha256(spatial_path),
            "features_file": str(feature_path.relative_to(args.out_dir)),
            "features_sha256": sha256(feature_path),
            "network_files": [
                {"path": str(path.relative_to(args.out_dir)), "sha256": sha256(path)}
                for path in network_files
            ],
        })

    manifest = {
        "dataset_name": description.get("Name"),
        "dataset_snapshot": snapshot,
        "dataset_doi": description.get("DatasetDOI"),
        "dataset_license": description.get("License"),
        "bids_version": description.get("BIDSVersion"),
        "dataset_references_and_links": description.get("ReferencesAndLinks", []),
        "how_to_acknowledge": description.get("HowToAcknowledge"),
        "analysis_generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_git_commit": run("git", "rev-parse", "HEAD", cwd=root),
        "analysis_git_commit": run(
            "git", "rev-parse", "HEAD", cwd=Path(__file__).resolve().parents[1]
        ),
        "random_state": args.seed,
        "technical_smoke_only": process_ids != cohort_ids or args.max_participants is not None,
        "cohort_limit": args.max_participants,
        "template_cohort_participant_ids": cohort_ids,
        "processed_participant_ids": list(process_ids),
        "deferred_participants": deferred,
        "metadata_provenance": metadata_provenance,
        "event_dictionary_file": str(event_dictionary_path.relative_to(args.out_dir)),
        "event_dictionary_sha256": sha256(event_dictionary_path),
        "participant_signal_provenance": participant_provenance,
        "software_versions": {
            "python": platform.python_version(),
            "numpy": __import__("numpy").__version__,
            "scipy": __import__("scipy").__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "mne": __import__("mne").__version__,
            "mne_connectivity": __import__("mne_connectivity").__version__,
            "pyprep": version("pyprep"),
        },
        "n_outer_folds": len(folds),
        "block_split_definitions": {
            str(n): block_split_manifest(n) for n in (8, 9)
        },
        "folds": fold_manifest,
        "extraction_order": "fit_fold_channel_and_geometry_templates_from_training_metadata; fetch_subject_once; extract_all_folds; drop_raw_annex_content",
        "spatial_template_definition": "outer-training-fold channel-wise median electrode coordinates in the BIDS-declared native coordinate system",
        "spatial_template_limit": "sensor geometry basis for consistent spatial reference/visualization; not a spatial filter, source-space atlas, or learned network topology",
        "preprocessing": "per-block padded 1-45 Hz filter and average EEG reference on full montage; source-paper -1.5..3.5 s epochs; spherical-spline CSD; crop to 0.1..1.9 s non-overlapping post-item connectivity window; AMICA and manual component/residual-artifact decisions not reproduced",
        "source_preprocessing_parameters": source_preprocessing_parameters(),
        "bad_channel_count": "PyPREP NoisyChannels unique bad_all channels on task-rest; RANSAC and correlation enabled; QC only, no interpolation",
        "resting_signal_quality": "median channel 10log10(P1-45Hz/P50-100Hz) on task-rest; Welch 4096 samples, 50% overlap, median averaging",
        "valid_epoch_count": (
            "for each source half, sum MNE-annotation-retained selected item epochs "
            "across memory and passive conditions before equal-count connectivity subsampling"
        ),
        "condition_specific_valid_epoch_counts": (
            "memory_available_epoch_count and passive_available_epoch_count are separately "
            "recorded per source half before connectivity subsampling"
        ),
        "network_epoch_counts_used": (
            "network_epochs_used_memory and network_epochs_used_passive report the actual "
            "fixed-count item epochs entering connectivity matrices"
        ),
        "min_common_epochs_per_block_condition": args.min_common_epochs,
        "min_common_epochs_status": "development-only; not frozen in the research plan",
        "confirmatory_model_ready": False,
        "status": "exploratory_partial_source_preprocessing_qc_measured_amica_manual_artifact_pending",
    }
    (args.out_dir / "subject_major_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "template_cohort_n": len(cohort_ids),
        "processed_participant_ids": list(process_ids),
        "n_folds": len(folds),
        "n_subjects_with_signal_provenance": len(participant_provenance),
        "confirmatory_model_ready": False,
        "output": str(args.out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
