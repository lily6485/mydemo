"""Theta-band connectivity and block-stability summaries."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import pearsonr


def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Connectivity matrix must be square")
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def block_stability(block_matrices: list[np.ndarray]) -> dict[str, float | int]:
    """Median Fisher-z correlation among block-wise upper-triangle networks."""
    if len(block_matrices) < 3:
        raise ValueError("At least 3 block networks are required for a stability estimate")
    shapes = {np.asarray(m).shape for m in block_matrices}
    if len(shapes) != 1:
        raise ValueError("All block matrices must use the same common-channel template")
    vectors = [upper_triangle(np.asarray(m)) for m in block_matrices]
    zs: list[float] = []
    for a, b in itertools.combinations(vectors, 2):
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < 3:
            continue
        if np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
            continue
        r = float(pearsonr(a[mask], b[mask]).statistic)
        r = float(np.clip(r, -0.999999, 0.999999))
        zs.append(float(np.arctanh(r)))
    if not zs:
        diagnostics = []
        for index, vector in enumerate(vectors):
            finite = vector[np.isfinite(vector)]
            diagnostics.append({
                "block_index": index,
                "finite_edges": int(finite.size),
                "edge_sd": float(np.std(finite)) if finite.size else None,
                "edge_min": float(np.min(finite)) if finite.size else None,
                "edge_max": float(np.max(finite)) if finite.size else None,
            })
        raise ValueError(
            "No estimable pairwise block correlations; upper-triangle diagnostics="
            f"{diagnostics}"
        )
    median_z = float(np.median(zs))
    return {
        "median_fisher_z": median_z,
        "median_r": float(np.tanh(median_z)),
        "n_block_pairs": len(zs),
    }


def debiased_wpli2(epochs: np.ndarray, sfreq: float, fmin: float = 4.0, fmax: float = 7.0) -> np.ndarray:
    """Estimate debiased squared wPLI with MNE-Connectivity.

    ``epochs`` must have shape (n_epochs, n_channels, n_times), using the same
    channels and epoch window for every block. The function deliberately does
    not perform artifact rejection or channel interpolation.
    """
    if epochs.ndim != 3 or epochs.shape[0] < 3:
        raise ValueError("Need >=3 epochs in (epochs, channels, time) format")
    if fmin <= 0 or fmax <= fmin:
        raise ValueError("Invalid frequency band")
    from mne_connectivity import spectral_connectivity_epochs

    # MNE-Connectivity stores only the requested connections. Its default
    # bivariate indexing computes the lower triangle; converting that sparse
    # result to a dense matrix leaves the upper triangle at zero. Our blueprint
    # explicitly vectorizes the upper triangle, so request those edges directly
    # and mirror the symmetric wPLI² values into a full matrix.
    n_channels = epochs.shape[1]
    edge_rows, edge_cols = np.triu_indices(n_channels, k=1)
    estimate = spectral_connectivity_epochs(
        epochs,
        method="wpli2_debiased",
        indices=(edge_rows, edge_cols),
        mode="multitaper",
        sfreq=float(sfreq),
        fmin=float(fmin),
        fmax=float(fmax),
        faverage=True,
        n_jobs=1,
        verbose=False,
    )
    edge_values = np.asarray(estimate.get_data(output="raveled"), dtype=float)
    if edge_values.ndim == 2 and edge_values.shape[-1] == 1:
        edge_values = edge_values[:, 0]
    if edge_values.shape != (len(edge_rows),):
        raise RuntimeError(
            f"Unexpected wPLI² edge output shape: {edge_values.shape}; "
            f"expected {(len(edge_rows),)}"
        )
    matrix = np.zeros((n_channels, n_channels), dtype=float)
    matrix[edge_rows, edge_cols] = edge_values
    matrix[edge_cols, edge_rows] = edge_values
    np.fill_diagonal(matrix, 0.0)
    return matrix
