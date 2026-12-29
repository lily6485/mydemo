#!/usr/bin/env python3
"""Validate the frozen technical Gate A required before human AMICA review.

This is a read-only audit. It never changes the original AMICA summary, labels
components, or marks a participant confirmatory-model-ready.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

import numpy as np

DATASET_COMMIT = "2b2929557878cbd1278c7ef5281f6f875b74152a"
DATASET_VERSION = "1.0.6"
AMICA_COMMIT = "2b364cd4a995c057a06409de55f0b8ada8a0f1d8"
UPSTREAM_READER_PATH = "loadmodout15.m"
EXPECTED_CHANNELS = 63
EXPECTED_SFREQ = 1000.0

# Only values that are both scientifically relevant to stopping/rank and
# echoed by the pinned AMICA runtime are compared here.
PARAM_LOG_MAP = {
    "block_size": "initial matrix block_size",
    "do_opt_block": "do_opt_block",
    "blk_min": "blk_min",
    "blk_step": "blk_step",
    "blk_max": "blk_max",
    "num_models": "number of models",
    "max_threads": "max_thrds",
    "use_min_dll": "use_min_dll",
    "min_dll": "min dll",
    "use_grad_norm": "use_grad_norm",
    "min_grad_norm": "min grad norm",
    "num_mix_comps": "number of density mixture components",
    "pdftype": "pdf type",
    "max_iter": "max_iter",
    "segment_end_iter": "segment_end_iter",
    "resume_iter": "resume_iter",
    "num_samples": "num_samples",
    "data_dim": "data_dim",
    "field_dim": "field_dim",
    "do_history": "do_history",
    "histstep": "histstep",
    "lrate": "initial lrate",
    "minlrate": "minimum lrate",
    "mineig": "minimum data covariance eigenvalue",
    "lratefact": "lrate factor",
    "rholrate": "initial rholrate",
    "rho0": "rho0",
    "minrho": "min rho",
    "maxrho": "max rho",
    "rholratefact": "rho lrate factor",
    "do_newton": "do_newton",
    "newt_start": "newt_start",
    "newt_ramp": "newt_ramp",
    "newtrate": "initial newton lrate",
    "do_reject": "do_reject",
    "numrej": "num reject",
    "rejsig": "reject sigma",
    "rejstart": "reject start",
    "rejint": "reject interval",
    "writestep": "write step",
    "write_nd": "write_nd",
    "write_LLt": "write_LLt",
    "decwindow": "dec window",
    "max_decs": "max_decs",
    "fix_init": "fix_init",
    "update_A": "update_A",
    "update_c": "update_c",
    "update_gm": "update_gm",
    "update_alpha": "update_alpha",
    "update_mu": "update_mu",
    "update_beta": "update_beta",
    "invsigmax": "invsigmax",
    "invsigmin": "invsigmin",
    "do_rho": "do_rho",
    "load_rej": "load_rej",
    "load_A": "load_A",
    "load_c": "load_c",
    "load_gm": "load_gm",
    "load_alpha": "load_alpha",
    "load_mu": "load_mu",
    "load_beta": "load_beta",
    "load_rho": "load_rho",
    "load_comp_list": "load_comp_list",
    "load_mean": "load_mean",
    "load_sphere": "load_sphere",
    "do_mean": "do_mean",
    "do_sphere": "do_sphere",
    "pcakeep": "pcakeep",
    "pcadb": "pcadb",
    "byte_size": "byte_size",
    "doscaling": "doscaling",
    "scalestep": "scalestep",
}

STOP_REASONS = {
    "gradient_norm_threshold",
    "likelihood_increment_threshold",
}


def preserve_bids_source_path(path: Path) -> Path:
    """Make a BIDS source path absolute without resolving its Git-annex symlink."""
    return path.absolute()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_unit(value: Any) -> str:
    text = str(value).strip().lower().replace("μ", "µ")
    if text in {"microv", "µv", "uv", "microvolt", "microvolts"}:
        return "microV"
    return text


def read_param_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="ascii").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            values[parts[0]] = parts[1].strip()
    return values


def parse_numeric_echoes(log_text: str) -> dict[str, float]:
    pattern = re.compile(
        r"^\s*(.*?)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*$"
    )
    echoes: dict[str, float] = {}
    for line in log_text.splitlines():
        match = pattern.match(line)
        if match:
            echoes[match.group(1).strip()] = float(match.group(2))
    return echoes


def parse_stop_reason(log_text: str) -> str:
    if "Exiting because norm of weight gradient less than" in log_text:
        return "gradient_norm_threshold"
    if "Exiting because likelihood increasing by less than" in log_text:
        return "likelihood_increment_threshold"
    if "Got NaN! Exiting" in log_text:
        return "nan_failure"
    if "minimum change threshold met, exiting loop" in log_text:
        return "minimum_change_after_likelihood_decrease"
    return "max_iter_or_unknown_exit"


def parse_last_iteration(log_text: str) -> dict[str, float | int]:
    pattern = re.compile(
        r"^\s*iter\s+(\d+)\s+lrate\s*=\s*([0-9.Ee+-]+)\s+"
        r"LL\s*=\s*([0-9.Ee+-]+)\s+nd\s*=\s*([0-9.Ee+-]+)"
    )
    matches = [pattern.match(line) for line in log_text.splitlines()]
    matches = [m for m in matches if m]
    if not matches:
        raise ValueError("AMICA log has no iteration line with LL and nd")
    m = matches[-1]
    return {
        "iteration": int(m.group(1)),
        "learning_rate": float(m.group(2)),
        "log_likelihood": float(m.group(3)),
        "nd_update_norm": float(m.group(4)),
    }


def _numeric(value: str) -> float:
    return float(value.strip())


def check_parameter_echoes(param: dict[str, str], echoes: dict[str, float]) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    failures: list[str] = []
    for param_key, log_key in PARAM_LOG_MAP.items():
        if param_key not in param:
            failures.append(f"input.param missing {param_key}")
            continue
        if log_key not in echoes:
            failures.append(f"AMICA log missing echoed value {log_key}")
            continue
        declared = _numeric(param[param_key])
        observed = echoes[log_key]
        equal = math.isclose(declared, observed, rel_tol=1e-8, abs_tol=1e-12)
        checked[param_key] = {
            "log_label": log_key,
            "declared": declared,
            "echoed": observed,
            "match": equal,
        }
        if not equal:
            failures.append(
                f"{param_key} mismatch: input.param={declared}, AMICA log={observed}"
            )
    if failures:
        raise ValueError("; ".join(failures))
    return checked


def validate_upstream_reader_dimensions(run_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    def read_f64(name: str) -> np.ndarray:
        path = run_dir / name
        if not path.is_file():
            raise ValueError(f"Missing AMICA output {name}")
        values = np.fromfile(path, dtype="<f8")
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"Empty or non-finite AMICA output {name}")
        return values

    gm = read_f64("gm")
    num_models = int(gm.size)
    if num_models != int(summary["num_models"]):
        raise ValueError("gm model count disagrees with AMICA summary")

    w_flat = read_f64("W")
    if w_flat.size % num_models:
        raise ValueError("W length is not divisible by model count")
    w_per_model = w_flat.size // num_models
    n_components = math.isqrt(w_per_model)
    if n_components * n_components != w_per_model:
        raise ValueError("Pinned loadmodout15 semantics cannot reshape W to square matrices")
    w = w_flat.reshape((n_components, n_components, num_models), order="F")

    mean = read_f64("mean")
    n_channels = int(mean.size)
    sphere_all = read_f64("S")
    sphere_count = n_channels * n_channels
    if sphere_all.size < sphere_count:
        raise ValueError("S is shorter than the full data-space dimensions requested by the pinned reader")
    sphere_flat = sphere_all[:sphere_count]
    sphere = sphere_flat.reshape((n_channels, n_channels), order="F")

    comp_path = run_dir / "comp_list"
    if not comp_path.is_file():
        raise ValueError("Missing AMICA output comp_list")
    comp_all = np.fromfile(comp_path, dtype="<i4")
    comp_count = n_components * num_models
    if comp_all.size < comp_count:
        raise ValueError("comp_list is shorter than the pinned reader requests")
    # loadmodout15.m reads exactly num_models*nw int values and ignores any tail.
    comp = comp_all[:comp_count]
    comp_trailing = comp_all[comp_count:]
    if comp.min() < 1 or comp.max() > n_components * num_models:
        raise ValueError("comp_list contains indices outside pinned reader bounds")
    if len(set(int(value) for value in comp)) != comp_count:
        raise ValueError("comp_list does not provide a unique component permutation")
    if comp_trailing.size and np.any(comp_trailing != 0):
        raise ValueError("comp_list contains nonzero trailing values ignored by the pinned reader")

    c_all = read_f64("c")
    c_count = n_components * num_models
    if c_all.size < c_count:
        raise ValueError("c is shorter than the pinned reader requests")
    c = c_all[:c_count]

    alpha = read_f64("alpha")
    denominator = n_components * num_models
    if alpha.size % denominator:
        raise ValueError("alpha cannot be reshaped by pinned reader semantics")
    n_mix = alpha.size // denominator
    mix_arrays: dict[str, np.ndarray] = {"alpha": alpha}
    for name in ("mu", "sbeta", "rho"):
        all_values = read_f64(name)
        required = n_mix * denominator
        if all_values.size < required:
            raise ValueError(f"{name} is shorter than the pinned reader requests")
        mix_arrays[name] = all_values[:required]
    if n_mix != int(summary["num_mix_comps"]):
        raise ValueError("Actual mixture dimension disagrees with summary")

    # loadmodout15.m derives data-space A from W and S; it does not read the
    # raw A file as the final mixing map.
    derived_mixing = np.linalg.pinv(w[:, :, 0] @ sphere[:n_components, :])
    if derived_mixing.shape != (n_channels, n_components):
        raise ValueError("Derived data-space mixing map has an unexpected shape")
    if not np.isfinite(derived_mixing).all():
        raise ValueError("Derived data-space mixing map is non-finite")

    # The binary A output is still part of the archived AMICA output manifest.
    a_raw = read_f64("A")
    if a_raw.size != n_components * n_components * num_models:
        raise ValueError("Raw A output dimensions disagree with the AMICA stage contract")

    if n_channels != int(summary["n_channels"]):
        raise ValueError("Full data-space dimension disagrees with AMICA summary")
    if n_components != int(summary["pcakeep"]):
        raise ValueError("Effective dimension derived from W disagrees with summary pcakeep")

    return {
        "reader": "sccn/amica loadmodout15.m",
        "reader_commit": AMICA_COMMIT,
        "reader_path": UPSTREAM_READER_PATH,
        "num_models": num_models,
        "effective_components_from_W": n_components,
        "full_data_space_dimension_from_mean_and_S": n_channels,
        "W_shape": [n_components, n_components, num_models],
        "S_shape": [n_channels, n_channels],
        "mean_shape": [n_channels, 1],
        "comp_list_shape": [n_components, num_models],
        "comp_list_total_values": int(comp_all.size),
        "comp_list_trailing_values_ignored_by_reader": int(comp_trailing.size),
        "comp_list_trailing_values_all_zero": bool(comp_trailing.size == 0 or np.all(comp_trailing == 0)),
        "c_shape": [n_components, num_models],
        "c_trailing_values_ignored_by_reader": int(c_all.size - c_count),
        "S_trailing_values_ignored_by_reader": int(sphere_all.size - sphere_count),
        "mixture_parameter_shape": [n_mix, n_components, num_models],
        "derived_data_space_mixing_shape": list(derived_mixing.shape),
        "raw_A_file_values": int(a_raw.size),
    }


def equivalent_filter_metadata(left: Any, right: Any) -> bool:
    """Compare frozen filter settings while accepting the documented legacy label."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False
    allowed_implementations = {
        "MNE Raw.filter",
        "MNE Raw.filter (same call as project eeg.load_raw_eeg)",
    }
    if left.get("implementation") not in allowed_implementations:
        return False
    if right.get("implementation") not in allowed_implementations:
        return False
    return all(
        left.get(key) == right.get(key)
        for key in ("l_freq_hz", "h_freq_hz", "mne_defaults")
    )


def expected_segment_end_iteration(summary: dict[str, Any]) -> int:
    """Return the cumulative AMICA segment end from its start and stage cap."""
    start = int(summary.get("optimizer_iteration_start", -1))
    stage_cap = int(summary.get("max_iter_per_stage", -1))
    if start < 0 or stage_cap < 1:
        raise ValueError("Invalid optimizer stage start or per-stage iteration cap")
    return start + stage_cap


def validate(
    run_dir: Path,
    checkpoint_dir: Path,
    channels_tsv: Path,
    sidecar_json: Path,
    upstream_reader: Path,
    prepared_fdt: Path | None = None,
    current_prep_json: Path | None = None,
    source_set_file: Path | None = None,
    source_fdt: Path | None = None,
) -> dict[str, Any]:
    summary = json.loads((run_dir / "amica_stage_summary.json").read_text())
    prep = json.loads((run_dir / "amica_preprocessing_metadata.json").read_text())
    runtime = json.loads((run_dir / "runtime_manifest.json").read_text())
    hashes = json.loads((run_dir / "sha256_manifest.json").read_text())
    log_text = (run_dir / "amica_run.log").read_text(encoding="utf-8", errors="replace")
    param_path = run_dir / "input.param"
    param = read_param_file(param_path)

    participant = str(summary.get("participant_id", ""))
    if not re.fullmatch(r"sub-\d{3}", participant):
        raise ValueError("Invalid participant ID")
    if prep.get("participant_id") != participant:
        raise ValueError("Participant ID mismatch between AMICA and preprocessing metadata")
    if summary.get("full_recording") is not True:
        raise ValueError("Gate A requires a full-recording AMICA fit")
    if summary.get("dataset_git_commit") != DATASET_COMMIT:
        raise ValueError("AMICA summary dataset commit is not the pinned OpenNeuro snapshot")
    if prep.get("dataset_git_commit") != DATASET_COMMIT or prep.get("dataset_version") != DATASET_VERSION:
        raise ValueError("Preprocessing metadata does not identify OpenNeuro v1.0.6 pinned commit")
    if prep.get("mne_version") != "1.13.2":
        raise ValueError("MNE version differs from the frozen AMICA preprocessing environment")
    if summary.get("upstream_amica_commit") != AMICA_COMMIT:
        raise ValueError("AMICA upstream source commit mismatch")
    if summary.get("optimizer_checkpoint_mode") != "exact_state_v1":
        raise ValueError("AMICA checkpoint is not the required exact-state mode")

    with channels_tsv.open("r", encoding="utf-8-sig", newline="") as stream:
        channel_rows = list(csv.DictReader(stream, delimiter="\t"))
    names = [str(row["name"]) for row in channel_rows]
    if len(channel_rows) != EXPECTED_CHANNELS or len(set(names)) != EXPECTED_CHANNELS:
        raise ValueError("BIDS channels.tsv must contain 63 unique EEG channels")
    if any(str(row.get("type")).strip() != "EEG" or normalize_unit(row.get("units")) != "microV" for row in channel_rows):
        raise ValueError("BIDS channels.tsv must declare all channels as EEG in microvolt units")
    if names != prep.get("channel_names"):
        raise ValueError("BIDS channel order differs from the AMICA preprocessing manifest")
    sidecar = json.loads(sidecar_json.read_text())
    if int(sidecar.get("EEGChannelCount", -1)) != EXPECTED_CHANNELS:
        raise ValueError("BIDS EEGChannelCount is not 63")
    if float(sidecar.get("SamplingFrequency", -1)) != EXPECTED_SFREQ:
        raise ValueError("BIDS SamplingFrequency is not 1000 Hz")
    if "RecordingDuration" in sidecar and not math.isclose(
        float(sidecar["RecordingDuration"]),
        float(prep.get("recording_duration_seconds", -2)),
        rel_tol=0.0,
        abs_tol=0.002,
    ):
        raise ValueError("BIDS RecordingDuration differs from preprocessing manifest")
    if sha256_file(channels_tsv) != prep.get("source_channels_tsv_sha256"):
        raise ValueError("BIDS channels.tsv SHA-256 differs from preprocessing manifest")
    if sha256_file(sidecar_json) != prep.get("source_sidecar_sha256"):
        raise ValueError("BIDS EEG sidecar SHA-256 differs from preprocessing manifest")

    n_channels = int(prep.get("n_channels", -1))
    n_samples = int(prep.get("n_samples", -1))
    sfreq = float(prep.get("sampling_rate_hz", -1))
    if n_channels != EXPECTED_CHANNELS or sfreq != EXPECTED_SFREQ or n_samples < 1:
        raise ValueError("Invalid full-recording dimensions in preprocessing manifest")
    if prep.get("input_units_from_bids") != "microV" or prep.get("mne_data_units") != "V":
        raise ValueError("Declared BIDS/MNE input units do not match the frozen scaling contract")
    if prep.get("amica_input_units") != "microV" or float(prep.get("mne_to_amica_scale_factor", -1)) != 1e6:
        raise ValueError("AMICA input scaling is not the frozen volts-to-microvolts conversion")
    if prep.get("amica_input_dtype") != "little-endian float32":
        raise ValueError("Unexpected AMICA input dtype")
    if "Fortran column-major" not in str(prep.get("amica_input_order", "")):
        raise ValueError("AMICA input order is not the documented Fortran column-major layout")
    if int(prep.get("amica_input_bytes", -1)) != n_channels * n_samples * 4:
        raise ValueError("AMICA input byte count disagrees with channels x samples x float32")
    if prep.get("amica_input_sha256") != summary.get("amica_input_sha256"):
        raise ValueError("AMICA input SHA-256 differs between run summary and preprocessing metadata")
    if not re.fullmatch(r"[0-9a-f]{64}", str(prep.get("source_set_sha256", ""))):
        raise ValueError("Source .set SHA-256 is missing or malformed")
    if source_set_file is not None and sha256_file(source_set_file) != prep.get("source_set_sha256"):
        raise ValueError("Pinned source .set SHA-256 differs from preprocessing manifest")
    if prep.get("source_data_storage_mode") == "external_fdt":
        if source_fdt is None or sha256_file(source_fdt) != prep.get("source_fdt_sha256"):
            raise ValueError("External source .fdt SHA-256 differs from preprocessing manifest")
    if current_prep_json is not None:
        current_prep = json.loads(current_prep_json.read_text())
        provenance_fields = (
            "participant_id", "dataset_version", "dataset_git_commit",
            # Compare source identity by verified content hash, not storage-specific locator.
            "source_set_sha256", "source_channels_tsv_sha256",
            "source_sidecar_sha256", "channel_names", "n_channels", "n_samples",
            "sampling_rate_hz", "recording_duration_seconds", "input_units_from_bids",
            "mne_data_units", "amica_input_units", "mne_to_amica_scale_factor",
            "amica_input_dtype", "amica_input_order", "amica_input_bytes",
            "amica_input_sha256", "filter", "reference", "reference_channel_count",
            "downsampled", "mne_version", "source_data_storage_mode",
            "source_fdt_sha256",
        )
        for field in provenance_fields:
            if field == "filter":
                matches = equivalent_filter_metadata(current_prep.get(field), prep.get(field))
            else:
                matches = current_prep.get(field) == prep.get(field)
            if not matches:
                raise ValueError(f"Recreated preprocessing metadata differs for {field}")
    if prepared_fdt is not None:
        if prepared_fdt.stat().st_size != int(prep.get("amica_input_bytes", -1)):
            raise ValueError("Recreated prepared FDT byte count differs from original")
        if sha256_file(prepared_fdt) != prep.get("amica_input_sha256"):
            raise ValueError("Recreated prepared FDT SHA-256 differs from original AMICA input")
    if prep.get("filter", {}).get("implementation") not in {
        "MNE Raw.filter",
        "MNE Raw.filter (same call as project eeg.load_raw_eeg)",
    }:
        raise ValueError("AMICA preprocessing filter implementation differs from the frozen recipe")
    if prep.get("filter", {}).get("l_freq_hz") != 1.0 or prep.get("filter", {}).get("h_freq_hz") != 45.0:
        raise ValueError("AMICA preprocessing filter differs from the frozen 1–45 Hz recipe")
    if prep.get("reference") != "average EEG reference" or int(prep.get("reference_channel_count", -1)) != EXPECTED_CHANNELS or prep.get("downsampled") is not False:
        raise ValueError("AMICA preprocessing reference/downsampling metadata is inconsistent")
    if summary.get("amica_input_units") != "microV" or summary.get("n_channels") != n_channels:
        raise ValueError("AMICA summary input units or channel count disagree with preprocessing")
    if summary.get("n_samples") != n_samples or float(summary.get("sampling_rate_hz", -1)) != sfreq:
        raise ValueError("AMICA summary sample count or sampling rate disagree with preprocessing")

    if sha256_file(param_path) != hashes.get("input.param"):
        raise ValueError("input.param SHA-256 differs from sha256_manifest")
    if int(param.get("doPCA", "-1")) != 1:
        raise ValueError("AMICA PCA/rank preprocessing flag differs from the frozen configuration")
    if int(param.get("resume_iter", "-1")) != int(summary.get("optimizer_iteration_start", -2)):
        raise ValueError("input.param resume_iter differs from optimizer checkpoint start")
    if int(param.get("segment_end_iter", "-1")) != expected_segment_end_iteration(summary):
        raise ValueError("input.param segment_end_iter differs from the cumulative stage end")
    if int(param.get("max_iter", "-1")) != int(summary.get("total_iteration_cap", -2)):
        raise ValueError("input.param max_iter differs from the declared global iteration cap")
    if int(param.get("max_threads", "-1")) != int(summary.get("threads", -2)):
        raise ValueError("input.param max_threads differs from the declared runtime thread count")
    if int(param.get("data_dim", "-1")) != n_channels or int(param.get("field_dim", "-1")) != n_samples:
        raise ValueError("input.param data dimensions differ from preprocessing metadata")
    if sha256_file(run_dir / "amica_run.log") != hashes.get("amica_run.log"):
        raise ValueError("AMICA log SHA-256 differs from sha256_manifest")
    if hashes != summary.get("output_sha256"):
        raise ValueError("sha256_manifest differs from the AMICA summary output hash map")
    for filename, digest in hashes.items():
        path = run_dir / filename
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Archived AMICA output hash mismatch: {filename}")
        # The checkpoint branch intentionally stores model/state artifacts but
        # not the per-run console log; that log remains in the result branch.
        if filename == "amica_run.log":
            continue
        checkpoint_file = checkpoint_dir / filename
        if not checkpoint_file.is_file() or sha256_file(checkpoint_file) != digest:
            raise ValueError(f"Private checkpoint hash mismatch: {filename}")

    if runtime.get("upstream_amica_commit") != AMICA_COMMIT:
        raise ValueError("Runtime manifest AMICA source commit mismatch")
    reader_commit = subprocess.run(
        ["git", "-C", str(upstream_reader.parent), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True
    ).stdout.strip()
    if reader_commit != AMICA_COMMIT:
        raise ValueError("Pinned upstream reader checkout commit mismatch")
    if runtime.get("optimizer_checkpoint_mode") != "exact_state_v1":
        raise ValueError("Runtime manifest checkpoint mode mismatch")
    if runtime.get("model_or_estimator_changed") is not False:
        raise ValueError("Runtime manifest indicates estimator changes")
    if runtime.get("declared_analysis_settings_changed") is not False:
        raise ValueError("Runtime manifest indicates analysis-setting changes")
    if runtime.get("binary_sha256") != summary.get("optimizer_binary_sha256"):
        raise ValueError("AMICA binary SHA-256 differs between runtime manifest and summary")
    if runtime.get("random_seed") != summary.get("random_seed"):
        raise ValueError("AMICA random seed differs between runtime manifest and summary")
    if runtime.get("patched_source_sha256") != summary.get("patched_source_sha256"):
        raise ValueError("Patched AMICA source hashes differ between runtime manifest and summary")
    if not re.fullmatch(r"[0-9a-f]{64}", str(runtime.get("binary_sha256", ""))):
        raise ValueError("AMICA binary SHA-256 is missing or malformed")

    echoes = parse_numeric_echoes(log_text)
    parameter_echoes = check_parameter_echoes(param, echoes)
    for key, value in summary.get("runtime_thresholds", {}).items():
        if key not in echoes or not math.isclose(float(value), echoes[key], rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f"Summary runtime threshold {key} does not match AMICA log echo")

    stop_reason = parse_stop_reason(log_text)
    if stop_reason != summary.get("stop_reason"):
        raise ValueError("AMICA stop reason differs between log and summary")
    converged = stop_reason in STOP_REASONS
    if converged is not (summary.get("convergence_criteria_met") is True):
        raise ValueError("AMICA convergence flag disagrees with explicit log stopping criterion")

    last_iter = parse_last_iteration(log_text)
    start_iter = int(summary.get("optimizer_iteration_start", 0))
    end_iter = int(summary.get("optimizer_iteration_end", -1))
    if end_iter - start_iter != int(summary.get("stage_iterations_completed", -1)):
        raise ValueError("AMICA iteration coordinates are internally inconsistent")
    if last_iter["iteration"] != end_iter:
        raise ValueError("Final AMICA log iteration differs from checkpoint summary")

    ll = np.fromfile(run_dir / "LL", dtype="<f8")
    good = np.flatnonzero(np.isfinite(ll) & (ll != 0.0))
    if not good.size or np.any(~np.isfinite(ll[: good[-1] + 1])) or np.any(ll[: good[-1] + 1] == 0.0):
        raise ValueError("LL file has no valid contiguous finite nonzero prefix")
    final_ll = float(ll[good[-1]])
    if int(good[-1]) + 1 != end_iter:
        raise ValueError("Last nonzero LL index differs from optimizer_iteration_end")
    if not math.isclose(final_ll, float(last_iter["log_likelihood"]), rel_tol=1e-8, abs_tol=1e-10):
        raise ValueError("Final LL binary value differs from the last AMICA log iteration")
    nd = float(last_iter["nd_update_norm"])
    if not math.isfinite(nd) or nd < 0:
        raise ValueError("Final reported AMICA nd/update norm is invalid")

    matrix_info = validate_upstream_reader_dimensions(run_dir, summary)

    for filename in ("amica_stage_summary.json", "sha256_manifest.json", "runtime_manifest.json"):
        if sha256_file(run_dir / filename) != sha256_file(checkpoint_dir / filename):
            raise ValueError(f"Private checkpoint metadata mismatch: {filename}")
    checkpoint_summary = json.loads((checkpoint_dir / "amica_stage_summary.json").read_text())
    for key in ("participant_id", "dataset_git_commit", "upstream_amica_commit",
                "amica_input_sha256", "checkpoint_state_sha256", "checkpoint_rng_state_sha256",
                "convergence_criteria_met", "cumulative_stage_iteration_count"):
        if checkpoint_summary.get(key) != summary.get(key):
            raise ValueError(f"Checkpoint/result summary mismatch for {key}")

    return {
        "participant_id": participant,
        "technical_gate_a_complete": True,
        "eligible_for_component_adjudication": bool(converged),
        "fit_usable_for_component_review": bool(converged),
        "component_adjudication_complete": False,
        "residual_epoch_review_complete": False,
        "confirmatory_model_ready": False,
        "checks": {
            "pinned_dataset_and_bids_identity": True,
            "channel_names_order_and_declared_units": True,
            "actual_amica_input_units_and_scaling": True,
            "parameter_file_matches_log_echoes": True,
            "runtime_binary_and_source_manifest": True,
            "all_output_hashes_match_private_checkpoint": True,
            "pinned_upstream_reader_matrix_dimensions": True,
            "finite_matrix_and_derived_map_checks": True,
            "explicit_stop_reason_and_convergence": True,
            "final_iteration_ll_and_update_norm": True,
        },
        "parameter_log_echoes": parameter_echoes,
        "matrix_dimensions": matrix_info,
        "final_optimizer": {
            "stop_reason": stop_reason,
            "convergence_criteria_met": bool(converged),
            "iteration_start": start_iter,
            "iteration_end": end_iter,
            "stage_iterations_completed": int(summary["stage_iterations_completed"]),
            "cumulative_stage_iteration_count": int(summary["cumulative_stage_iteration_count"]),
            "final_log_likelihood": final_ll,
            "final_reported_nd_update_norm": nd,
        },
        "input_provenance": {
            "dataset_version": prep["dataset_version"],
            "dataset_git_commit": prep["dataset_git_commit"],
            "source_set_file": prep["source_set_file"],
            "source_set_sha256": prep["source_set_sha256"],
            "channels_tsv_sha256": prep["source_channels_tsv_sha256"],
            "sidecar_sha256": prep["source_sidecar_sha256"],
            "amica_input_sha256": prep["amica_input_sha256"],
            "amica_input_units": prep["amica_input_units"],
            "mne_to_amica_scale_factor": prep["mne_to_amica_scale_factor"],
        },
        "upstream_reader": {
            "repository": "sccn/amica",
            "commit": AMICA_COMMIT,
            "path": UPSTREAM_READER_PATH,
            "sha256": sha256_file(upstream_reader),
        },
        "original_summary_flags": {
            "technical_gate_a_complete": summary.get("technical_gate_a_complete"),
            "fit_usable_for_component_review": summary.get("fit_usable_for_component_review"),
            "component_adjudication_complete": summary.get("component_adjudication_complete"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--channels-tsv", required=True, type=Path)
    parser.add_argument("--sidecar-json", required=True, type=Path)
    parser.add_argument("--upstream-reader", required=True, type=Path)
    parser.add_argument("--prepared-fdt", type=Path)
    parser.add_argument("--current-prep-json", type=Path)
    parser.add_argument("--source-set-file", type=Path)
    parser.add_argument("--source-fdt", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    result = validate(
        args.run_dir.resolve(), args.checkpoint_dir.resolve(),
        args.channels_tsv.resolve(), args.sidecar_json.resolve(),
        args.upstream_reader.resolve(),
        args.prepared_fdt.resolve() if args.prepared_fdt else None,
        args.current_prep_json.resolve() if args.current_prep_json else None,
        preserve_bids_source_path(args.source_set_file) if args.source_set_file else None,
        args.source_fdt.resolve() if args.source_fdt else None,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "participant_id": result["participant_id"],
        "technical_gate_a_complete": result["technical_gate_a_complete"],
        "eligible_for_component_adjudication": result["eligible_for_component_adjudication"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
