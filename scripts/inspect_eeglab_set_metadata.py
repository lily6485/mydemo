from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from pymatreader import read_mat


def summarize(value: Any, *, depth: int = 0, key: str = "") -> Any:
    if depth > 4:
        return "<max-depth>"
    if isinstance(value, dict):
        return {str(k): summarize(v, depth=depth + 1, key=str(k)) for k, v in list(value.items())[:80]}
    if isinstance(value, (list, tuple)):
        return [summarize(v, depth=depth + 1, key=key) for v in value[:80]]
    if isinstance(value, np.ndarray):
        arr = np.asarray(value)
        result = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        if arr.size <= 256 and ("reject" in key.lower() or key.lower().startswith("rej") or "chansind" in key.lower() or arr.dtype.kind in "US"):
            result["values"] = [x.item() if isinstance(x, np.generic) else x for x in arr.reshape(-1).tolist()]
        return result
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")[:12000]
    if isinstance(value, str):
        return value[:12000]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:1000]


def collect_text(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, bytes):
        return [value.decode("utf-8", errors="replace")]
    if isinstance(value, dict):
        return sum((collect_text(v) for v in value.values()), [])
    if isinstance(value, (list, tuple, np.ndarray)):
        return sum((collect_text(v) for v in np.asarray(value, dtype=object).reshape(-1)), [])
    return []


def find_key(value: Any, target: str) -> Any:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() == target.lower():
                return child
            found = find_key(child, target)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = find_key(child, target)
            if found is not None:
                return found
    return None



def summarize_ica_state(mat: dict[str, Any]) -> dict[str, Any]:
    matrix_summary = {}
    nonempty = {}
    for name in ("icaweights", "icasphere", "icawinv", "icachansind"):
        value = mat.get(name)
        if value is not None:
            arr = np.asarray(value)
            matrix_summary[name] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "size": int(arr.size),
                "finite": bool(np.isfinite(arr).all()) if arr.dtype.kind in "fiu" else None,
            }
            nonempty[name] = bool(arr.ndim == 2 and arr.size > 0) if name != "icachansind" else bool(arr.size > 0)
    has_decomposition = all(
        nonempty.get(name, False)
        for name in ("icaweights", "icasphere", "icawinv")
    )
    reject = mat.get("reject")
    mask = find_key(reject, "gcompreject")
    mask_key_present = mask is not None
    mask_array = np.asarray(mask).squeeze() if mask_key_present else np.asarray([])
    mask_nonempty = bool(mask_array.size > 0)
    rejected = (
        np.flatnonzero(mask_array.astype(bool)).astype(int).tolist()
        if mask_nonempty and mask_array.size <= 2048 else None
    )
    return {
        "ica_matrix_summary": matrix_summary,
        "has_ica_decomposition": has_decomposition,
        "component_rejection_mask_key_present": mask_key_present,
        "component_rejection_mask_present": mask_nonempty,
        "component_rejection_mask_shape": list(mask_array.shape) if mask_key_present else None,
        "rejected_component_indices_zero_based": rejected,
        "n_rejected_components": len(rejected) if rejected is not None else None,
        "reject_fields_summary": summarize(reject, key="reject"),
    }


def inspect(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        root_keys = sorted(str(x) for x in handle.keys())
        root_shapes, root_groups = {}, {}
        for name in root_keys:
            obj = handle[name]
            if isinstance(obj, h5py.Dataset):
                root_shapes[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            elif isinstance(obj, h5py.Group):
                root_groups[name] = sorted(str(x) for x in obj.keys())[:100]
        nested = {
            group: sorted(str(x) for x in handle[group].keys())[:100]
            for group in ("reject", "etc")
            if group in handle and isinstance(handle[group], h5py.Group)
        }

    names = ["icaweights", "icasphere", "icawinv", "icachansind", "reject", "history", "etc"]
    mat = read_mat(str(path), variable_names=names)
    ica_state = summarize_ica_state(mat)
    history = " ".join(collect_text(mat.get("history")))[:20000]
    ica_fields = [k for k in root_keys if any(t in k.lower() for t in ("ica", "reject", "amica"))]
    return {
        "file_bytes": path.stat().st_size,
        "format": "MATLAB-v7.3/HDF5",
        "root_keys": root_keys,
        "root_dataset_shapes": root_shapes,
        "root_group_children": root_groups,
        "reject_and_etc_children": nested,
        "ica_or_rejection_root_fields": ica_fields,
        **ica_state,
        "history_text": history,
        "history_mentions_amica": "amica" in history.lower(),
        "history_mentions_runamica": "runamica" in history.lower(),
        "history_mentions_runica": "runica" in history.lower(),
        "etc_summary": summarize(mat.get("etc"), key="etc"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("eeglab-metadata.json"))
    args = parser.parse_args()
    result = inspect(args.set_file)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
