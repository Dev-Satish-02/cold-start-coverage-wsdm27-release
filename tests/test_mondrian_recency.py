"""
Correctness tests for coldstart.mondrian_recency. Run with:
    pip install pytest
    pytest -q tests/

Core test: two groups ("easy"/"hard", as in test_mondrian.py) that ALSO
each have their own INTRA-group concept drift (as in
test_recency_weighted.py) -- score level shifts partway through each
group's own calibration timeline, and test data matches the LATE-
period level for both groups. Flat Mondrian (group-conditional, but
pooling early+late within each group) should still undercover both
groups, since each group's threshold is dragged down by its own early,
now-stale examples. Mondrian + within-group recency weighting should
fix both simultaneously -- confirming the combined method addresses a
failure mode neither Mondrian alone nor global recency
weighting alone can.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import coverage  # noqa: E402
from coldstart.mondrian import mondrian_calibrate, mondrian_thresholds_for_rows  # noqa: E402
from coldstart.mondrian_recency import mondrian_recency_weighted_calibrate  # noqa: E402


def _group_and_drift_scenario(rng, n_per_group=20_000):
    groups = np.array(["easy"] * n_per_group + ["hard"] * n_per_group)
    # within-group rank order 0..n_per_group-1 for each group separately
    timestamps = np.concatenate([np.arange(n_per_group), np.arange(n_per_group)])

    def scored(base_level, n):
        rank = np.arange(n)
        drift = (rank >= n // 2) * 0.3  # score jumps up partway through THIS group's own timeline
        return np.clip(base_level + drift + rng.normal(0, 0.03, n), 0, 1)

    calib_scores = np.concatenate([scored(0.2, n_per_group), scored(0.6, n_per_group)])

    # test matches each group's LATE-period level (test immediately follows calib)
    test_groups = np.array(["easy"] * n_per_group + ["hard"] * n_per_group)
    test_scores = np.concatenate(
        [
            np.clip(0.5 + rng.normal(0, 0.03, n_per_group), 0, 1),
            np.clip(0.9 + rng.normal(0, 0.03, n_per_group), 0, 1),
        ]
    )
    return groups, timestamps, calib_scores, test_groups, test_scores


def test_flat_mondrian_undercovers_under_intragroup_drift():
    rng = np.random.default_rng(0)
    calib_groups, _, calib_scores, test_groups, test_scores = _group_and_drift_scenario(rng)

    alpha = 0.1
    q_hat_by_group = mondrian_calibrate(calib_scores, calib_groups, alpha)
    thresholds = mondrian_thresholds_for_rows(test_groups, q_hat_by_group)
    covered = coverage(test_scores, thresholds)

    easy_coverage = covered[test_groups == "easy"].mean()
    hard_coverage = covered[test_groups == "hard"].mean()
    # flat Mondrian correctly separates easy/hard, but within EACH group
    # it's still calibrated on a mix of stale (early) and current (late)
    # behavior -- both should undercover relative to the 0.90 target.
    assert easy_coverage < 0.85
    assert hard_coverage < 0.85


def test_mondrian_plus_recency_fixes_intragroup_drift():
    rng = np.random.default_rng(1)
    calib_groups, calib_timestamps, calib_scores, test_groups, test_scores = _group_and_drift_scenario(rng)

    alpha = 0.1
    q_hat_by_group = mondrian_recency_weighted_calibrate(
        calib_scores, calib_groups, calib_timestamps, half_life_frac=0.15, alpha=alpha
    )
    thresholds = mondrian_thresholds_for_rows(test_groups, q_hat_by_group)
    covered = coverage(test_scores, thresholds)

    easy_coverage = covered[test_groups == "easy"].mean()
    hard_coverage = covered[test_groups == "hard"].mean()
    assert abs(easy_coverage - 0.9) < 0.04
    assert abs(hard_coverage - 0.9) < 0.04


def test_recency_weighted_groups_report_effective_sample_size():
    rng = np.random.default_rng(2)
    calib_groups, calib_timestamps, calib_scores, _, _ = _group_and_drift_scenario(rng, n_per_group=5000)

    result = mondrian_recency_weighted_calibrate(
        calib_scores, calib_groups, calib_timestamps, half_life_frac=0.1, alpha=0.1
    )
    for group in ["easy", "hard"]:
        assert result[group]["n_calib"] == 5000
        assert 0 < result[group]["effective_sample_size"] < 5000


def test_within_group_ranking_ignores_other_group():
    # Corrupting "easy"'s timestamps (but not its scores or "hard"'s
    # anything) must not change "hard"'s threshold -- ranking is
    # computed independently per group, not globally.
    rng = np.random.default_rng(3)
    calib_groups, calib_timestamps, calib_scores, _, _ = _group_and_drift_scenario(rng, n_per_group=3000)

    result_a = mondrian_recency_weighted_calibrate(
        calib_scores, calib_groups, calib_timestamps, half_life_frac=0.2, alpha=0.1
    )
    shuffled_timestamps = calib_timestamps.copy()
    easy_mask = calib_groups == "easy"
    shuffled_timestamps[easy_mask] = rng.permutation(shuffled_timestamps[easy_mask])
    result_b = mondrian_recency_weighted_calibrate(
        calib_scores, calib_groups, shuffled_timestamps, half_life_frac=0.2, alpha=0.1
    )
    assert result_a["hard"]["q_hat"] == result_b["hard"]["q_hat"]


def test_recent_window_fixes_intragroup_drift_and_keeps_right_count():
    # Same planted scenario as the M5 test: flat Mondrian undercovers
    # both groups; calibrating each group on only its most recent
    # examples (all from the late, test-like regime) should fix both.
    from coldstart.mondrian_recency import mondrian_recent_window_calibrate

    rng = np.random.default_rng(4)
    calib_groups, calib_timestamps, calib_scores, test_groups, test_scores = _group_and_drift_scenario(rng)
    result = mondrian_recent_window_calibrate(
        calib_scores, calib_groups, calib_timestamps, window_frac=0.2, alpha=0.1
    )
    for group in ["easy", "hard"]:
        assert result[group]["n_kept"] == int(np.ceil(0.2 * 20_000))
    thresholds = mondrian_thresholds_for_rows(test_groups, result)
    covered = coverage(test_scores, thresholds)
    assert abs(covered[test_groups == "easy"].mean() - 0.9) < 0.03
    assert abs(covered[test_groups == "hard"].mean() - 0.9) < 0.03


def test_recent_window_full_window_equals_plain_mondrian():
    from coldstart.mondrian_recency import mondrian_recent_window_calibrate

    rng = np.random.default_rng(5)
    calib_groups, calib_timestamps, calib_scores, _, _ = _group_and_drift_scenario(rng, n_per_group=4000)
    full = mondrian_recent_window_calibrate(calib_scores, calib_groups, calib_timestamps, 1.0, 0.1)
    plain = mondrian_calibrate(calib_scores, calib_groups, 0.1)
    for group in ["easy", "hard"]:
        assert full[group]["q_hat"] == plain[group]["q_hat"]


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))