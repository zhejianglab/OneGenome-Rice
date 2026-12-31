"""Uniform-null normalization and indel-aware coordinate aggregation."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def uniform_causal_expectation(
    length: int,
    horizon: int,
    include_self: bool = True,
    require_full_horizon: bool = True,
) -> np.ndarray:
    """Expected band column score under uniform full-causal attention.

    With zero-based token key ``p`` and inclusive self, the explicit expectation is

        E[p] = Σ(q=p..p+D) 1/(q+1).

    Positions lacking all requested query rows are NaN when
    ``require_full_horizon`` is true; this implements direction-boundary trimming.
    """
    if length < 0 or horizon < 0:
        raise ValueError("length and horizon must be non-negative")
    expectation = np.full(length, np.nan, dtype=np.float64)
    harmonic = np.empty(length + 1, dtype=np.float64)
    harmonic[0] = 0.0
    if length:
        harmonic[1:] = np.cumsum(1.0 / np.arange(1, length + 1, dtype=np.float64))
    for p in range(length):
        first_q = p if include_self else p + 1
        last_q = p + horizon
        if require_full_horizon and last_q >= length:
            continue
        last_q = min(last_q, length - 1)
        if first_q <= last_q:
            expectation[p] = harmonic[last_q + 1] - harmonic[first_q]
    return expectation


def normalize_token_scores(
    scores: np.ndarray,
    horizon: int,
    include_self: bool = True,
    require_full_horizon: bool = True,
) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    expectation = uniform_causal_expectation(values.shape[-1], horizon, include_self, require_full_horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = values / expectation
    normalized[..., ~np.isfinite(expectation)] = np.nan
    return normalized.astype(np.float32, copy=False)


def collapse_coordinate_means(
    positions_1based: np.ndarray,
    token_scores: np.ndarray,
    core_start: int,
    core_end: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mean-collapse duplicate token coordinates within one sample/window.

    ``core_start``/``core_end`` are BED coordinates. Returned indices address the
    tile matrix and therefore equal ``reference_position_1based - core_start - 1``.
    """
    positions = np.asarray(positions_1based, dtype=np.int64)
    scores = np.asarray(token_scores, dtype=np.float64)
    if positions.shape != scores.shape:
        raise ValueError("positions and token_scores must have identical shape")
    valid = (
        np.isfinite(scores)
        & (positions >= core_start + 1)
        & (positions <= core_end)
    )
    if not np.any(valid):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    local = positions[valid] - (core_start + 1)
    values = scores[valid]
    unique, inverse = np.unique(local, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    return unique.astype(np.int64), (sums / counts).astype(np.float32)


def accumulate_sample_window(
    sample_sums: np.ndarray,
    sample_counts: np.ndarray,
    local_indices: np.ndarray,
    collapsed_scores: np.ndarray,
) -> None:
    """Accumulate one sample/window using that sample's independent counts."""
    if sample_sums.ndim != 1 or sample_counts.ndim != 1:
        raise ValueError("sample_sums and sample_counts must be one-dimensional")
    if sample_sums.shape != sample_counts.shape:
        raise ValueError("sum/count arrays must have identical shape")
    indices = np.asarray(local_indices, dtype=np.int64)
    values = np.asarray(collapsed_scores, dtype=np.float32)
    if indices.shape != values.shape:
        raise ValueError("indices and collapsed_scores must have identical shape")
    np.add.at(sample_sums, indices, values)
    np.add.at(sample_counts, indices, 1)


def finalize_means_inplace(sums: np.ndarray, counts: np.ndarray) -> None:
    """Convert accumulated sums to float32 means, retaining NaN for no coverage."""
    if sums.shape != counts.shape:
        raise ValueError("sum/count arrays must have identical shape")
    covered = counts > 0
    sums[covered] /= counts[covered]
    sums[~covered] = np.nan
