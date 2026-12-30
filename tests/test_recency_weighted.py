"""
Correctness tests for coldstart.recency_weighted. Run with:
    pip install pytest
    pytest -q tests/

Core test: constructs a synthetic CONCEPT drift scenario -- the covariate's own
distribution is IDENTICAL throughout calib and test (no covariate shift at all,
unlike test_weighted_conformal.py's scenario), but the relationship between
covariate and score changes partway through the calibration window, matching
test's relationship only in the later part of calib. This mirrors the real
data: item_coldness's marginal distribution barely shifts, but the model's
actual relevance for a given item drifts underneath it. Standard conformal
(pooling early and late calib) should undercover; recency weighting (favoring
late calib, which matches test) should fix it. A covariate-shift approach could
NOT fix this (there's no covariate shift to detect).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import calibrate_threshold, coverage  # noqa: E402
from coldstart.recency_weighted import (  # noqa: E402
    effective_sample_size,
    recency_weighted_calibrate,
    recency_weights,
)


def _concept_drift_scenario(rng, n_calib=30_000, n_test=10_000):
    # Covariate x has the SAME distribution throughout -- no covariate
    # shift. timestamps 0..n_calib-1 for calib (chronological order).
    calib_x = rng.uniform(0, 1, n_calib)
    calib_timestamps = np.arange(n_calib)
    # Concept drift: score = x/2 for the first half of calib (in time),
    # score = x/2 + 0.3 for the second half -- the covariate-outcome
    # RELATIONSHIP shifts partway through, not the covariate itself.
    relationship_shift = (calib_timestamps >= n_calib // 2) * 0.3
    calib_scores = np.clip(calib_x / 2 + relationship_shift + rng.normal(0, 0.03, n_calib), 0, 1)

    # test_x has the SAME distribution as calib (no covariate shift),
    # and test's relationship matches the LATE-calib relationship
    # (test immediately follows the end of calib).
    test_x = rng.uniform(0, 1, n_test)
    test_scores = np.clip(test_x / 2 + 0.3 + rng.normal(0, 0.03, n_test), 0, 1)
    return calib_x, calib_timestamps, calib_scores, test_x, test_scores


def test_standard_conformal_undercovers_under_concept_drift():
    rng = np.random.default_rng(0)
    _, _, calib_scores, _, test_scores = _concept_drift_scenario(rng)

    alpha = 0.1
    q_hat = calibrate_threshold(calib_scores, alpha)
    covered = coverage(test_scores, q_hat)
    assert covered.mean() < 0.85  # meaningfully below the 0.90 target


def test_recency_weighting_restores_coverage_under_concept_drift():
    rng = np.random.default_rng(1)
    _, calib_timestamps, calib_scores, _, test_scores = _concept_drift_scenario(rng)

    alpha = 0.1
    q_hat_unweighted = calibrate_threshold(calib_scores, alpha)
    unweighted_coverage = coverage(test_scores, q_hat_unweighted).mean()

    weights = recency_weights(calib_timestamps, half_life_frac=0.15)
    q_hat_weighted = recency_weighted_calibrate(calib_scores, weights, alpha)
    weighted_coverage = coverage(test_scores, q_hat_weighted).mean()

    assert abs(weighted_coverage - 0.9) < abs(unweighted_coverage - 0.9)
    assert 0.85 < weighted_coverage < 0.97


def test_recency_weights_favor_recent_points():
    ts = np.arange(1000)
    w = recency_weights(ts, half_life_frac=0.1)
    # most recent point (highest timestamp) must have the largest weight
    assert w[-1] == w.max()
    # weight must be monotonically non-decreasing with timestamp/rank
    order = np.argsort(ts)
    assert np.all(np.diff(w[order]) >= -1e-12)


def test_effective_sample_size_bounds():
    n = 10_000
    # equal weights -> effective sample size == n
    ess_equal = effective_sample_size(np.ones(n))
    assert abs(ess_equal - n) < 1e-6

    # heavily decayed weights -> effective sample size << n
    w_decayed = recency_weights(np.arange(n), half_life_frac=0.01)
    ess_decayed = effective_sample_size(w_decayed)
    assert ess_decayed < n * 0.1


def test_half_life_frac_validation():
    with pytest.raises(ValueError):
        recency_weights(np.arange(100), half_life_frac=0.0)
    with pytest.raises(ValueError):
        recency_weights(np.arange(100), half_life_frac=1.5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
