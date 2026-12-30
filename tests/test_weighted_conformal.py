"""
Correctness tests for coldstart.weighted_conformal. Run with:
    pip install pytest
    pytest -q tests/

Core test: constructs a synthetic scenario with a KNOWN, planted
covariate shift (calib covariate ~ Uniform[0,2], test covariate ~
Uniform[1,3] -- partial overlap, shifted mean, mirroring how an item's
coldness distribution can drift between the calibration and test
windows) where the nonconformity score is a function of the covariate.
Standard (unweighted) conformal should UNDERCOVER on test because it's
calibrated on a population skewed toward lower covariate values than
test actually has. Weighted conformal, reweighting by the estimated
density ratio, should restore coverage close to nominal.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import calibrate_threshold, coverage  # noqa: E402
from coldstart.weighted_conformal import (  # noqa: E402
    estimate_density_ratio_bins,
    weighted_calibrate_by_bin,
)


def _shifted_covariate_scenario(rng, n=30_000):
    # Score increases with covariate x (plus noise) -- a stand-in for
    # "items with more accumulated exposure score systematically
    # differently." Test's covariate distribution is shifted toward
    # higher x than calib's, so test's TRUE score distribution runs
    # higher than what calib alone would suggest.
    calib_x = rng.uniform(0, 2, n)
    test_x = rng.uniform(1, 3, n)
    calib_scores = np.clip(calib_x / 4 + rng.normal(0, 0.05, n), 0, 1)
    test_scores = np.clip(test_x / 4 + rng.normal(0, 0.05, n), 0, 1)
    return calib_x, calib_scores, test_x, test_scores


def test_standard_conformal_undercovers_under_planted_shift():
    # Sanity check on the synthetic setup: confirms the shift actually
    # breaks standard conformal, so the weighted-CP test below
    # has something to correct.
    rng = np.random.default_rng(0)
    _, calib_scores, _, test_scores = _shifted_covariate_scenario(rng)

    alpha = 0.1
    q_hat = calibrate_threshold(calib_scores, alpha)
    covered = coverage(test_scores, q_hat)
    assert covered.mean() < 0.86  # meaningfully below the 0.90 target


def test_weighted_conformal_restores_coverage_under_shift():
    rng = np.random.default_rng(1)
    calib_x, calib_scores, test_x, test_scores = _shifted_covariate_scenario(rng)

    alpha = 0.1
    q_hat_unweighted = calibrate_threshold(calib_scores, alpha)
    unweighted_coverage = coverage(test_scores, q_hat_unweighted).mean()

    bins = estimate_density_ratio_bins(calib_x, test_x, n_bins=20)
    thresholds_per_test_bin = weighted_calibrate_by_bin(
        calib_scores, bins.clipped_ratio_per_bin[bins.calib_bin_idx],
        n_test_bins=len(bins.clipped_ratio_per_bin),
        ratio_per_bin=bins.clipped_ratio_per_bin, alpha=alpha,
    )
    test_thresholds = thresholds_per_test_bin[bins.test_bin_idx]
    weighted_coverage = coverage(test_scores, test_thresholds).mean()

    # Weighted CP with an ESTIMATED (not oracle) density ratio, plus
    # weight clipping, is expected to be somewhat conservative -- it
    # need not land exactly on 0.90. What matters is that it's
    # substantially closer to nominal than the unweighted baseline,
    # and within a broad sane band (not wildly overcorrecting to ~1.0
    # or failing to move at all).
    assert abs(weighted_coverage - 0.9) < abs(unweighted_coverage - 0.9)
    assert 0.85 < weighted_coverage < 0.97


def test_weight_clipping_bounds_extreme_ratios():
    rng = np.random.default_rng(2)
    # A bin with almost no calib data but plenty of test data should
    # get a huge raw ratio -- clipping must bound it.
    calib_x = np.concatenate([rng.uniform(0, 1, 9990), rng.uniform(9, 10, 10)])
    test_x = np.concatenate([rng.uniform(0, 1, 5000), rng.uniform(9, 10, 5000)])
    bins = estimate_density_ratio_bins(calib_x, test_x, n_bins=10, clip_percentiles=(5, 95))

    assert bins.raw_ratio_per_bin.max() > bins.clipped_ratio_per_bin.max()
    assert np.isfinite(bins.clipped_ratio_per_bin).all()


def test_severe_shift_returns_infinite_threshold():
    # If the point mass at infinity alone exceeds the required (1-alpha)
    # mass, the correct answer is an unbounded prediction set -- must
    # be surfaced as np.inf, not silently clipped to something finite.
    from coldstart.weighted_conformal import (
        weighted_quantile_per_test_bin,
        weighted_threshold_for_test_weight,
    )

    calib_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    calib_weights = np.ones(5)
    precomputed = weighted_quantile_per_test_bin(calib_scores, calib_weights, alpha=0.1)

    # A test point with enormous weight relative to total calib weight
    # (5) should push the required mass past what calib alone provides.
    q = weighted_threshold_for_test_weight(precomputed, w_test=1000.0, alpha=0.1)
    assert q == np.inf


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
