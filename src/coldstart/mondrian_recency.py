"""
Mondrian conformal prediction combined with within-bucket recency
weighting (M5), plus a hard recent-window variant (M6).

Mondrian calibration conditions on the item coldness bucket but pools
the bucket's entire calibration history. Global recency weighting does
not distinguish cold items, which enter continuously throughout the
calibration window. Here calibration examples are stratified by bucket
first and then weighted by recency relative to that bucket's own
timeline (Barber et al.'s non-exchangeable weighting, applied per group
rather than globally).

Comparing M5 and M6 against plain Mondrian (M2) separates intra-bucket
temporal drift from the residual undercoverage that comes from how
little the model can learn about any single cold item.
"""

from __future__ import annotations

import numpy as np

from coldstart.recency_weighted import effective_sample_size, recency_weights
from coldstart.weighted_conformal import (
    weighted_quantile_per_test_bin,
    weighted_threshold_for_test_weight,
)


def mondrian_recency_weighted_calibrate(
    calib_scores: np.ndarray,
    calib_groups: np.ndarray,
    calib_timestamps: np.ndarray,
    half_life_frac: float,
    alpha: float,
) -> dict:
    """
    Per-group threshold, with each group's calibration examples
    weighted by recency relative to that group's own timeline (rank is
    computed within the group, not globally). Combines Mondrian
    stratification with recency weighting.

    Returns {group_name: {"q_hat", "n_calib", "effective_sample_size"}}
    -- same shape as coldstart.mondrian.mondrian_calibrate's output
    (with effective_sample_size added), so
    coldstart.mondrian.mondrian_thresholds_for_rows() works unchanged
    on the result.
    """
    result = {}
    for group in np.unique(calib_groups):
        mask = calib_groups == group
        group_scores = calib_scores[mask]
        group_timestamps = calib_timestamps[mask]
        weights = recency_weights(group_timestamps, half_life_frac)
        precomputed = weighted_quantile_per_test_bin(group_scores, weights, alpha)
        q_hat = weighted_threshold_for_test_weight(precomputed, w_test=1.0, alpha=alpha)
        result[str(group)] = {
            "q_hat": q_hat,
            "n_calib": int(mask.sum()),
            "effective_sample_size": effective_sample_size(weights),
        }
    return result


def mondrian_recent_window_calibrate(
    calib_scores: np.ndarray,
    calib_groups: np.ndarray,
    calib_timestamps: np.ndarray,
    window_frac: float,
    alpha: float,
) -> dict:
    """
    Baseline for M5: plain (unweighted) Mondrian CP calibrated on only
    the MOST RECENT window_frac of each group's own calibration
    examples -- a hard window instead of an exponential decay.
    M5's selected half-life is the smallest value tried on every run, so
    it effectively calibrates each bucket on its most recent few percent
    of examples. If this baseline matches M5, recency within a bucket
    matters but the exponential form does not.

    Uses the standard finite-sample split-conformal quantile on the
    kept examples (coldstart.conformal.calibrate_threshold), so each
    group's threshold carries the usual guarantee if its recent window
    is exchangeable with the test period.

    Returns {group: {"q_hat", "n_calib", "n_kept"}} -- same shape as
    coldstart.mondrian.mondrian_calibrate (plus n_kept).
    """
    from coldstart.conformal import calibrate_threshold

    if not 0 < window_frac <= 1:
        raise ValueError("window_frac must be in (0, 1]")
    result = {}
    for group in np.unique(calib_groups):
        mask = calib_groups == group
        group_scores = calib_scores[mask]
        order = np.argsort(calib_timestamps[mask], kind="mergesort")
        n_keep = max(1, int(np.ceil(window_frac * mask.sum())))
        kept = group_scores[order[-n_keep:]]
        result[str(group)] = {
            "q_hat": calibrate_threshold(kept, alpha),
            "n_calib": int(mask.sum()),
            "n_kept": int(n_keep),
        }
    return result