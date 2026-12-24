from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mne
import numpy as np

from pamica.mne_compat import AMICAICA
from cogsci_network_stability.preprocessing import apply_average_reference
from cogsci_network_stability.amica_status import classify_amica_fit_status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("amica-benchmark.json"))
    parser.add_argument("--start-seconds", type=float, default=240.0)
    parser.add_argument("--duration-seconds", type=float, default=300.0)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20271223)
    args = parser.parse_args()

    raw = mne.io.read_raw_eeglab(args.set_file, preload=False, verbose="ERROR")
    raw.pick("eeg")
    sfreq = float(raw.info["sfreq"])
    start = args.start_seconds
    stop = start + args.duration_seconds
    if stop > raw.times[-1]:
        raise ValueError(f"Requested benchmark window ends at {stop}, recording ends at {raw.times[-1]}")
    segment = raw.copy().crop(tmin=start, tmax=stop).load_data()
    raw.close()
    segment.filter(1.0, 45.0, picks="eeg", verbose="ERROR")
    apply_average_reference(segment)

    rank = len(segment.ch_names) - 1
    ica = AMICAICA(n_models=1, n_mix=3, random_state=args.seed)
    tic = time.perf_counter()
    ica.fit(
        segment,
        picks="eeg",
        pcakeep=rank,
        max_iter=args.max_iter,
        lrate=0.05,
        do_newton=True,
    )
    elapsed = time.perf_counter() - tic
    maps = np.asarray(ica.get_components(), dtype=float)
    sources = ica.get_sources(segment)
    sample = sources.get_data(start=0, stop=min(1000, sources.n_times))
    fit_status = classify_amica_fit_status(
        bool(getattr(ica, "converged_", False)),
        getattr(ica, "stop_reason_", None),
    )
    result = {
        "participant_id": "sub-032",
        "recording_sampling_rate_hz": sfreq,
        "fit_window_start_seconds": start,
        "fit_window_duration_seconds": args.duration_seconds,
        "fit_window_samples": int(segment.n_times),
        "n_eeg_channels": len(segment.ch_names),
        "pcakeep": rank,
        "n_models": 1,
        "n_mix": 3,
        "max_iter": args.max_iter,
        "lrate": 0.05,
        "do_newton": True,
        "random_state": args.seed,
        "fit_elapsed_seconds": elapsed,
        **fit_status,
        "stop_reason": getattr(ica, "stop_reason_", None),
        "n_components": int(getattr(ica, "n_components_", maps.shape[1])),
        "component_maps_shape": list(maps.shape),
        "component_maps_finite": bool(np.isfinite(maps).all()),
        "first_1000_component_samples_finite": bool(np.isfinite(sample).all()),
        "status": "benchmark_only_not_applied_to_confirmatory_features",
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    segment.close()


if __name__ == "__main__":
    main()
