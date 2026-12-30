"""
Non-exchangeable (recency-weighted) split conformal prediction (Barber,
Candes, Ramdas & Tibshirani, 2023, "Conformal Prediction Beyond
Exchangeability"), M4.

Unlike the covariate-shift weighting in weighted_conformal.py, the
weights here depend only on recency, not on any covariate or on the
test point. Calibration examples are weighted by how close to the test
window they occurred, via a fixed exponential decay over their rank in
time. Every test point therefore shares the same single weighted
threshold, in contrast to Mondrian calibration, which stratifies by a
snapshot bucket label.

Weight: w_i = rho ** (n_calib - rank_i), where rank_i is calib example
i's 1-indexed position when calib is sorted by timestamp ascending
(rank_i = n_calib is the most recent calib point, with weight
rho**0 = 1; rank_i = 1, the oldest, gets the smallest weight). rho is
parameterized via half_life_frac: the fraction of the calibration
window (in rank terms, so it is independent of the timestamp unit) at
which weight decays to 0.5 of the most recent point's weight. Values
close to 1 barely discount old points (nearly standard conformal);
values close to 0 use effectively only the most recent calibration
points (small effective sample size, noisier threshold).
effective_sample_size() is reported alongside every result so that
tradeoff is visible.
"""

from __future__ import annotations

import numpy as np

from coldstart.weighted_conformal import (
    weighted_quantile_per_test_bin,
    weighted_threshold_for_test_weight,
)


def recency_weights(calib_timestamps: np.ndarray, half_life_frac: float) -> np.ndarray:
    """
    Returns one weight per calib row, aligned with calib_timestamps'
    original order (NOT sorted) -- rank is computed internally from the
    timestamps, so callers don't need to pre-sort.
    """
    if not 0 < half_life_frac <= 1:
        raise ValueError("half_life_frac must be in (0, 1]")
    n = len(calib_timestamps)
    if n == 0:
        return np.array([])
    order = np.argsort(calib_timestamps, kind="mergesort")
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(1, n + 1)  # rank=n is most recent

    half_life_ranks = max(half_life_frac * n, 1e-9)
    rho = 0.5 ** (1.0 / half_life_ranks)
    return rho ** (n - rank)


def effective_sample_size(weights: np.ndarray) -> float:
    """
    Kish's effective sample size: (sum w)^2 / sum(w^2). A heavily
    decayed weighting can have a raw n_calib in the millions but an
    effective sample size of a few thousand -- report this explicitly
    so a seemingly well-powered threshold isn't silently much noisier
    than it looks.
    """
    if len(weights) == 0:
        return 0.0
    return float((weights.sum() ** 2) / (weights ** 2).sum())


def recency_weighted_calibrate(
    calib_scores: np.ndarray,
    calib_weights: np.ndarray,
    alpha: float,
) -> float:
    """
    Single global threshold -- every test point shares it (see module
    docstring for how this differs from the per-test-bin
    thresholds of weighted_conformal.py). The test point's own weight is fixed at 1.0, per
    Barber et al.'s framework (not estimated from any covariate).
    """
    precomputed = weighted_quantile_per_test_bin(calib_scores, calib_weights, alpha)
    return weighted_threshold_for_test_weight(precomputed, w_test=1.0, alpha=alpha)
