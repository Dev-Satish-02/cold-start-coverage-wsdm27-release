"""
Mondrian (group-conditional) split conformal prediction: instead of one
global threshold, calibrate a SEPARATE q_hat per group (here: a
coldness bucket), using only that group's own calibration examples,
then apply each test row's OWN group's threshold at evaluation time.

Mondrian calibration has the same finite-sample marginal guarantee as
standard split conformal, but holds conditionally within each group
(Vovk, 2003), which pooled conformal lacks. It is the natural first fix
for undercoverage on the item `cold` bucket under standard conformal.

A group with few calibration examples gets a noisy, unstable
threshold, so every function here reports n_calib_in_group alongside
every result. This matters most for the `zero_shot` bucket.
"""

from __future__ import annotations

import numpy as np

from coldstart.conformal import calibrate_threshold


def mondrian_calibrate(
    calib_scores: np.ndarray,
    calib_groups: np.ndarray,
    alpha: float,
) -> dict:
    """
    Returns {group_name: {"q_hat": float, "n_calib": int}} -- one
    threshold per distinct value in calib_groups, each computed using
    ONLY that group's own calib_scores. Groups are never pooled here --
    pooling across groups is exactly what makes standard conformal
    standard conformal.
    """
    result = {}
    for group in np.unique(calib_groups):
        mask = calib_groups == group
        group_scores = calib_scores[mask]
        q_hat = calibrate_threshold(group_scores, alpha)
        result[str(group)] = {"q_hat": q_hat, "n_calib": int(mask.sum())}
    return result


def mondrian_thresholds_for_rows(
    row_groups: np.ndarray,
    q_hat_by_group: dict,
) -> np.ndarray:
    """
    Maps each row's group label to that group's calibrated q_hat,
    producing a per-row threshold array aligned with row_groups (for
    use with coldstart.conformal.coverage() and predicted_set_sizes(),
    both of which accept a per-row threshold array).

    Raises if a row's group has no calibration threshold -- for
    coldness buckets built identically on calib and test (assign_coldness_buckets from
    splits.py, applied once and shared), this
    should never happen, so it is not silently given a default.
    """
    out = np.empty(len(row_groups), dtype=np.float64)
    missing = set()
    for i, group in enumerate(row_groups):
        entry = q_hat_by_group.get(str(group))
        if entry is None:
            missing.add(group)
            out[i] = np.nan
        else:
            out[i] = entry["q_hat"]
    if missing:
        raise ValueError(
            f"{len(missing)} distinct group(s) present in row_groups have no "
            f"calibration threshold (calib and test buckets must match): {missing}"
        )
    return out