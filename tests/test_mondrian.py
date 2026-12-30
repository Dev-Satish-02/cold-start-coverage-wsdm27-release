"""
Correctness tests for coldstart.mondrian. Run with:
    pip install pytest
    pytest -q tests/

The core test here directly demonstrates the property this module
exists for: when two groups have systematically DIFFERENT
nonconformity score distributions (the synthetic analogue of "cold"
vs "warm" items), standard (pooled) conformal gives good OVERALL
coverage but bad PER-GROUP coverage, while Mondrian fixes the
per-group coverage at the cost of nothing but a separate threshold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import calibrate_threshold, coverage  # noqa: E402
from coldstart.mondrian import mondrian_calibrate, mondrian_thresholds_for_rows  # noqa: E402


def _two_group_synthetic_scores(rng, n_per_group=20_000):
    # Group "easy": nonconformity scores concentrated near 0 (model is
    # confident and usually right) -- like a warm, well-known item.
    # Group "hard": scores skewed toward 1 (model is much less
    # confident) -- like a cold, barely-seen item. Same alpha=0.1
    # target for both, but their SCORE DISTRIBUTIONS genuinely differ,
    # which is exactly what breaks a single pooled threshold.
    easy = rng.beta(2, 8, size=n_per_group)  # concentrated low
    hard = rng.beta(8, 2, size=n_per_group)  # concentrated high
    groups = np.array(["easy"] * n_per_group + ["hard"] * n_per_group)
    scores = np.concatenate([easy, hard])
    return scores, groups


def test_pooled_conformal_undercovers_the_hard_group():
    # Sanity check on the synthetic setup itself: a single global
    # threshold calibrated on the POOLED (both-groups) distribution
    # should look fine marginally but undercover the "hard" group --
    # the effect seen on real data, in a controlled setting.
    rng = np.random.default_rng(0)
    calib_scores, calib_groups = _two_group_synthetic_scores(rng)
    test_scores, test_groups = _two_group_synthetic_scores(rng)

    alpha = 0.1
    q_hat = calibrate_threshold(calib_scores, alpha)
    covered = coverage(test_scores, q_hat)

    marginal = covered.mean()
    hard_coverage = covered[test_groups == "hard"].mean()
    easy_coverage = covered[test_groups == "easy"].mean()

    assert abs(marginal - 0.9) < 0.02  # marginal guarantee holds
    assert hard_coverage < 0.85  # but the hard group is meaningfully undercovered
    assert easy_coverage > 0.9  # while the easy group is overcovered


def test_mondrian_fixes_per_group_coverage():
    rng = np.random.default_rng(1)
    calib_scores, calib_groups = _two_group_synthetic_scores(rng)
    test_scores, test_groups = _two_group_synthetic_scores(rng)

    alpha = 0.1
    q_hat_by_group = mondrian_calibrate(calib_scores, calib_groups, alpha)
    thresholds = mondrian_thresholds_for_rows(test_groups, q_hat_by_group)
    covered = coverage(test_scores, thresholds)

    hard_coverage = covered[test_groups == "hard"].mean()
    easy_coverage = covered[test_groups == "easy"].mean()

    # Both groups should now independently land near the 90% target --
    # standard conformal (previous test) cannot do this when group
    # distributions differ.
    assert abs(hard_coverage - 0.9) < 0.02
    assert abs(easy_coverage - 0.9) < 0.02


def test_mondrian_uses_only_own_group_calibration_data():
    rng = np.random.default_rng(2)
    calib_scores, calib_groups = _two_group_synthetic_scores(rng, n_per_group=5000)

    q_hat_a = mondrian_calibrate(calib_scores, calib_groups, alpha=0.1)

    # Corrupt only the "easy" group's calib scores -- "hard" group's
    # threshold must be completely unaffected, proving no pooling.
    corrupted = calib_scores.copy()
    corrupted[calib_groups == "easy"] = 0.999
    q_hat_b = mondrian_calibrate(corrupted, calib_groups, alpha=0.1)

    assert q_hat_a["hard"]["q_hat"] == q_hat_b["hard"]["q_hat"]
    assert q_hat_a["easy"]["q_hat"] != q_hat_b["easy"]["q_hat"]


def test_missing_group_raises():
    q_hat_by_group = {"easy": {"q_hat": 0.5, "n_calib": 100}}
    with pytest.raises(ValueError):
        mondrian_thresholds_for_rows(np.array(["easy", "hard"]), q_hat_by_group)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))