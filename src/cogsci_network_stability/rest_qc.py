"""Independent resting-state EEG quality covariates.

PyPREP is used only to quantify noisy channels; it does not interpolate or
alter the memory-task EEG used for network estimation.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch


def compute_resting_qc(
    raw,
    *,
    random_state: int = 20271223,
    run_ransac: bool = True,
) -> dict[str, object]:
    """Return PyPREP bad-channel count and a robust resting log-SNR proxy.

    bad_channel_count is the number of unique channels returned by
    pyprep.NoisyChannels.find_all_bads. resting_signal_quality is the median
    across EEG channels of 10*log10(P[1,45] / P[50,100]) using Welch PSD
    (4096-sample Hann windows, 50% overlap, median averaging). Higher values
    indicate less high-frequency noise relative to the 1-45 Hz signal band.
    """
    from pyprep import NoisyChannels

    eeg = raw.copy().pick("eeg")
    sfreq = float(eeg.info["sfreq"])
    if sfreq <= 200:
        raise ValueError("Resting QC requires sampling rate >200 Hz for the 50-100 Hz noise band")
    if len(eeg.ch_names) < 8:
        raise ValueError("Resting QC requires at least eight EEG channels")
    if eeg.n_times < 4096:
        raise ValueError("Resting recording is too short for the predefined Welch window")

    detector = NoisyChannels(
        eeg,
        do_detrend=True,
        random_state=random_state,
        matlab_strict=False,
        ransac=run_ransac,
        correlation=True,
        reject_by_annotation="omit",
    )
    detector.find_all_bads(ransac=run_ransac, channel_wise=False)
    bad_by_method = detector.get_bads(as_dict=True)
    bad_channels = sorted(set(str(x) for x in bad_by_method.get("bad_all", [])))

    data = eeg.get_data(picks="eeg")
    nperseg = min(4096, data.shape[-1])
    freqs, psd = welch(
        data,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
        average="median",
    )
    signal_band = (freqs >= 1.0) & (freqs <= 45.0)
    noise_band = (freqs >= 50.0) & (freqs <= 100.0)
    if signal_band.sum() < 2 or noise_band.sum() < 2:
        raise RuntimeError("Insufficient Welch frequency bins for resting SNR")
    signal_power = trapezoid(psd[:, signal_band], x=freqs[signal_band], axis=-1)
    noise_power = trapezoid(psd[:, noise_band], x=freqs[noise_band], axis=-1)
    snr_db = 10.0 * np.log10(
        np.maximum(signal_power, np.finfo(float).tiny)
        / np.maximum(noise_power, np.finfo(float).tiny)
    )
    quality = float(np.nanmedian(snr_db))
    if not np.isfinite(quality):
        raise RuntimeError("Resting signal-quality estimate is not finite")

    return {
        "bad_channel_count": int(len(bad_channels)),
        "bad_channels": bad_channels,
        "bad_channels_by_method": {
            str(k): sorted(set(str(x) for x in v))
            for k, v in bad_by_method.items()
        },
        "resting_signal_quality": quality,
        "resting_signal_quality_definition": (
            "median_channel_10log10_P1-45Hz_over_P50-100Hz; "
            "Welch 4096-sample Hann windows, 50% overlap, median average"
        ),
        "bad_channel_method": (
            f"PyPREP NoisyChannels defaults; random_state={random_state}; "
            f"RANSAC={run_ransac}; correlation=True; QC only, no interpolation"
        ),
        "resting_sampling_rate_hz": sfreq,
        "resting_duration_seconds": float(eeg.n_times / sfreq),
        "resting_n_eeg_channels": int(len(eeg.ch_names)),
    }
