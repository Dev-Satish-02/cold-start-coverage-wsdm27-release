"""
Weighted split conformal prediction (Tibshirani, Barber, Candes & Ramdas,
2019, "Conformal Prediction Under Covariate Shift") for item-side drift
that Mondrian bucketing does not fully absorb.

A Mondrian bucket is a snapshot label: an item's coldness bucket is
fixed once, while its popularity can keep drifting between the
calibration and test windows. Weighted conformal replaces the discrete
bucket with a continuous reweighting of calibration examples by how
similar their covariate (item_coldness at the time of the interaction)
is to the covariate distribution actually seen at test time.

Covariate and density ratio: we use item_coldness itself
as the shift covariate. The density ratio
w(x) = p_test(x) / p_calib(x) is estimated via many fine quantile bins
(computed on the POOLED calib+test covariate distribution, so both
sides share bin edges) and simple relative-frequency counting per bin
rather than a fitted model (e.g. logistic regression), which would add
its own assumptions.

Weight clipping: an unclipped density-ratio estimate can itself cause
undercoverage when a bin has very few calibration points (a noisy
ratio) or the shift is heavy-tailed -- exactly the failure mode
described in recent covariate-shift-conformal work (e.g. weight-
clipping methods for unbounded shifts). Raw per-bin ratios are clipped
to a percentile range before use; both the raw and clipped ratios are
returned so the clipping's effect is visible, not hidden.

Weighted quantile: implements the exact formula from Tibshirani et al.
2019 (not a simplified/unnormalized approximation) -- for a test point
with weight w_test, the calibration scores are weighted by
w(x_i) / (sum_j w(x_j) + w_test), and an explicit point mass
w_test / (sum_j w(x_j) + w_test) is reserved at +infinity. If that
point mass alone exceeds alpha, the correct answer is that the
prediction set must be unbounded (include everything), returned as
q_hat = np.inf.

Real-target and UNK-target rows: calibration is fit using only real-target
rows (callers filter these first; see scripts/weighted_conformal_eval.py).
UNK-target rows get a separate pooled, unweighted threshold, because the
shared UNK embedding makes bucket or covariate membership uninformative
for those rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DensityRatioBins:
    bin_edges: np.ndarray  # (n_bins+1,) edges over the covariate, pooled calib+test
    raw_ratio_per_bin: np.ndarray  # (n_bins,) unclipped test_frac / calib_frac
    clipped_ratio_per_bin: np.ndarray  # (n_bins,) after percentile clipping
    calib_bin_idx: np.ndarray  # (n_calib,) which bin each calib row falls in
    test_bin_idx: np.ndarray  # (n_test,) which bin each test row falls in


def estimate_density_ratio_bins(
    calib_covariate: np.ndarray,
    test_covariate: np.ndarray,
    n_bins: int = 20,
    clip_percentiles: tuple[float, float] = (1.0, 99.0),
    smoothing: float = 1.0,
) -> DensityRatioBins:
    """
    Bins are quantile edges of the POOLED (calib+test) covariate, so
    every bin has some data from both sides by construction. Per-bin
    ratio = (test_count/n_test) / (calib_count/n_calib), i.e. how much
    more (or less) prevalent that covariate range is at test time than
    it was at calibration time. `smoothing` adds a small constant count
    to both calib and test bin counts before computing the ratio (avoids
    divide-by-zero and tames the noisiest, near-empty bins) -- this is
    separate from, and in addition to, the percentile clipping below.
    """
    pooled = np.concatenate([calib_covariate, test_covariate])
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.unique(np.quantile(pooled, quantiles))
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    actual_n_bins = len(bin_edges) - 1

    calib_bin_idx = np.clip(np.digitize(calib_covariate, bin_edges[1:-1]), 0, actual_n_bins - 1)
    test_bin_idx = np.clip(np.digitize(test_covariate, bin_edges[1:-1]), 0, actual_n_bins - 1)

    n_calib, n_test = len(calib_covariate), len(test_covariate)
    calib_counts = np.bincount(calib_bin_idx, minlength=actual_n_bins).astype(np.float64)
    test_counts = np.bincount(test_bin_idx, minlength=actual_n_bins).astype(np.float64)

    calib_frac = (calib_counts + smoothing) / (n_calib + smoothing * actual_n_bins)
    test_frac = (test_counts + smoothing) / (n_test + smoothing * actual_n_bins)
    raw_ratio = test_frac / calib_frac

    lo, hi = np.percentile(raw_ratio, clip_percentiles)
    clipped_ratio = np.clip(raw_ratio, lo, hi)

    return DensityRatioBins(
        bin_edges=bin_edges,
        raw_ratio_per_bin=raw_ratio,
        clipped_ratio_per_bin=clipped_ratio,
        calib_bin_idx=calib_bin_idx,
        test_bin_idx=test_bin_idx,
    )


def weighted_quantile_per_test_bin(
    calib_scores: np.ndarray,
    calib_weights: np.ndarray,
    alpha: float,
) -> dict:
    """
    Precomputes everything needed to answer "what's the weighted
    (1-alpha) quantile for a test point with weight w_test?" for ANY
    w_test, in O(log n) per query after an O(n log n) setup -- since
    all test points share the SAME calibration set and calib_weights,
    only w_test (and the normalizing denominator) changes per query.

    Returns a dict with sorted_scores, sorted_cumweight (cumulative sum
    of calib_weights in score-sorted order), and total_calib_weight --
    pass these to weighted_threshold_for_test_weight().
    """
    order = np.argsort(calib_scores, kind="mergesort")
    sorted_scores = calib_scores[order]
    sorted_weights = calib_weights[order]
    sorted_cumweight = np.cumsum(sorted_weights)
    return {
        "sorted_scores": sorted_scores,
        "sorted_cumweight": sorted_cumweight,
        "total_calib_weight": float(sorted_cumweight[-1]) if len(sorted_cumweight) else 0.0,
    }


def weighted_threshold_for_test_weight(precomputed: dict, w_test: float, alpha: float) -> float:
    """
    The exact Tibshirani et al. 2019 weighted quantile: calibration
    score s_i gets normalized weight w_i / (total_calib_weight +
    w_test), and an explicit point mass w_test / (total_calib_weight +
    w_test) sits at +infinity. Returns the smallest q_hat such that the
    weighted calibration mass at or below q_hat is >= 1 - alpha, or
    np.inf if even including ALL calibration mass isn't enough (i.e.
    the required (1-alpha) mass can only be reached by the point mass
    at infinity).
    """
    denom = precomputed["total_calib_weight"] + w_test
    if denom <= 0:
        return np.inf
    target_mass = (1 - alpha) * denom
    cumweight = precomputed["sorted_cumweight"]
    if len(cumweight) == 0 or cumweight[-1] < target_mass:
        return np.inf
    idx = np.searchsorted(cumweight, target_mass, side="left")
    return float(precomputed["sorted_scores"][idx])


def weighted_calibrate_by_bin(
    calib_scores: np.ndarray,
    calib_weights: np.ndarray,
    n_test_bins: int,
    ratio_per_bin: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Convenience wrapper: computes the weighted threshold for EACH
    distinct test bin once (test points sharing a bin share the same
    w_test = ratio_per_bin[bin], hence the same threshold), returning
    a (n_test_bins,) array of thresholds indexed by bin id. Callers map
    each test row's own bin id into this array to get its threshold.
    """
    precomputed = weighted_quantile_per_test_bin(calib_scores, calib_weights, alpha)
    return np.array(
        [weighted_threshold_for_test_weight(precomputed, ratio_per_bin[b], alpha) for b in range(n_test_bins)]
    )
