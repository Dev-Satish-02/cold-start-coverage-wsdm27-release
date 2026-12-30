"""
Correctness tests for coldstart.online_cp. Run with:
    pytest -q tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import calibrate_threshold  # noqa: E402
from coldstart.online_cp import aci_bucketed, conformal_quantile_sorted, rolling_window_thresholds  # noqa: E402

BUCKETS = ["cold", "medium", "warm"]


def _drift_stream(rng, n_cal=4000, n_test=20000):
    """One bucket whose scores drift upward through time: calibration
    scores ~ U(0, 1), test scores ~ U(shift_t, 1 + shift_t) with shift
    growing linearly to 0.3 -- a static threshold must fall behind."""
    cal = rng.uniform(0, 1, n_cal)
    shift = np.linspace(0, 0.3, n_test)
    test = rng.uniform(0, 1, n_test) + shift
    return cal, test


def test_quantile_matches_calibrate_threshold_and_aci_conventions():
    rng = np.random.default_rng(0)
    for n in (7, 50, 999):
        s = rng.normal(size=n)
        ss = np.sort(s)
        for a in (0.01, 0.1, 0.33, 0.9):
            assert conformal_quantile_sorted(ss, a) == calibrate_threshold(s, a)
    assert conformal_quantile_sorted(np.sort(rng.normal(size=10)), 0.0) == float("inf")
    assert conformal_quantile_sorted(np.sort(rng.normal(size=10)), -0.2) == float("inf")
    assert conformal_quantile_sorted(np.sort(rng.normal(size=10)), 1.0) == float("-inf")


def test_aci_with_zero_step_equals_static_threshold():
    rng = np.random.default_rng(1)
    cal, test = _drift_stream(rng)
    buckets = np.array(["cold"] * len(test), dtype=object)
    thr_all, thr_own, _ = aci_bucketed({"cold": cal}, test, buckets, np.ones(len(test), bool), 0.1, 0.0, ["cold"])
    static = calibrate_threshold(cal, 0.1)
    assert np.all(thr_own == static)
    assert np.all(thr_all[:, 0] == static)


def test_static_undercovers_under_drift_but_aci_recovers_long_run_coverage():
    rng = np.random.default_rng(2)
    cal, test = _drift_stream(rng)
    buckets = np.array(["cold"] * len(test), dtype=object)
    static_cov = (test <= calibrate_threshold(cal, 0.1)).mean()
    _, thr_own, _ = aci_bucketed({"cold": cal}, test, buckets, np.ones(len(test), bool), 0.1, 0.01, ["cold"])
    aci_cov = (test <= thr_own).mean()
    assert static_cov < 0.80                 # drift breaks the static threshold
    assert abs(aci_cov - 0.90) < 0.01        # ACI's long-run guarantee: average coverage -> 1 - alpha


def test_aci_buckets_are_independent():
    rng = np.random.default_rng(3)
    cal_a, test_a = _drift_stream(rng)
    cal_b = rng.uniform(0, 1, 4000)
    # interleave: even positions bucket "cold" (drifting), odd positions "warm" (stationary)
    n = len(test_a)
    scores = np.empty(2 * n)
    scores[0::2] = test_a
    scores[1::2] = rng.uniform(0, 1, n)
    labels = np.array(["cold", "warm"] * n, dtype=object)
    thr_all, _, _ = aci_bucketed({"cold": cal_a, "warm": cal_b}, scores, labels, np.ones(2 * n, bool),
                                 0.1, 0.01, ["cold", "warm"])
    # run warm alone: its threshold path must be identical, unaffected by cold's updates
    thr_warm_alone, _, _ = aci_bucketed({"warm": cal_b}, scores[1::2], labels[1::2], np.ones(n, bool),
                                        0.1, 0.01, ["warm"])
    assert np.array_equal(thr_all[1::2, 1], thr_warm_alone[:, 0])


def test_unk_instances_do_not_update_any_bucket():
    rng = np.random.default_rng(4)
    cal, test = _drift_stream(rng, n_test=2000)
    buckets = np.array(["cold"] * len(test), dtype=object)
    is_real = np.zeros(len(test), bool)  # every instance UNK-labeled
    thr_all, thr_own, final = aci_bucketed({"cold": cal}, test, buckets, is_real, 0.1, 0.05, ["cold"])
    assert np.all(np.isnan(thr_own))
    assert final["cold"] == 0.1
    assert np.all(thr_all[:, 0] == calibrate_threshold(cal, 0.1))


def test_rolling_never_uses_the_chunk_it_predicts():
    rng = np.random.default_rng(5)
    n = 6000
    ts = np.sort(rng.integers(0, 1_000_000, n)).astype(float)
    scores = rng.uniform(0, 1, n)
    buckets = rng.choice(BUCKETS, n).astype(object)
    starts = np.quantile(ts, [0.5, 0.6, 0.7, 0.8, 0.9])
    n_keep = {b: 400 for b in BUCKETS}
    base = rolling_window_thresholds(scores, buckets, ts, starts, n_keep, 0.1, BUCKETS)

    # corrupt every score inside chunk 2 ([starts[2], starts[3])): chunk 2's own thresholds must not move
    inside = (ts >= starts[2]) & (ts < starts[3])
    corrupted = scores.copy()
    corrupted[inside] = 5.0
    after = rolling_window_thresholds(corrupted, buckets, ts, starts, n_keep, 0.1, BUCKETS)
    assert np.array_equal(base[:3], after[:3])       # chunks 0-2 cannot see chunk 2's labels
    assert not np.array_equal(base[3], after[3])     # chunk 3 legitimately does


def test_rolling_recovers_coverage_under_drift():
    rng = np.random.default_rng(6)
    n_cal, n_test = 5000, 20000
    ts = np.arange(n_cal + n_test, dtype=float)
    shift = np.concatenate([np.zeros(n_cal), np.linspace(0, 0.3, n_test)])
    scores = rng.uniform(0, 1, n_cal + n_test) + shift
    buckets = np.array(["cold"] * (n_cal + n_test), dtype=object)
    test_ts = ts[n_cal:]
    starts = np.quantile(test_ts, np.linspace(0, 1, 11)[:-1])
    thr = rolling_window_thresholds(scores, buckets, ts, starts, {"cold": 1000}, 0.1, ["cold"])
    chunk = np.searchsorted(starts[1:], test_ts, side="right")
    rolled_cov = (scores[n_cal:] <= thr[chunk, 0]).mean()
    static_cov = (scores[n_cal:] <= calibrate_threshold(scores[:n_cal], 0.1)).mean()
    assert static_cov < 0.80
    assert rolled_cov > static_cov + 0.08


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))


def test_lag_zero_matches_previous_behaviour():
    rng = np.random.default_rng(7)
    n = 6000
    ts = np.sort(rng.integers(0, 1_000_000, n)).astype(float)
    scores = rng.uniform(0, 1, n)
    buckets = rng.choice(BUCKETS, n).astype(object)
    starts = np.quantile(ts, [0.5, 0.6, 0.7, 0.8, 0.9])
    n_keep = {b: 400 for b in BUCKETS}
    default = rolling_window_thresholds(scores, buckets, ts, starts, n_keep, 0.1, BUCKETS)
    explicit = rolling_window_thresholds(scores, buckets, ts, starts, n_keep, 0.1, BUCKETS, lag=0.0)
    assert np.array_equal(default, explicit)


def test_negative_lag_rejected():
    rng = np.random.default_rng(8)
    ts = np.arange(100, dtype=float)
    scores = rng.uniform(0, 1, 100)
    buckets = np.array(["cold"] * 100, dtype=object)
    with pytest.raises(ValueError):
        rolling_window_thresholds(scores, buckets, ts, np.array([50.0]), {"cold": 10}, 0.1, ["cold"], lag=-1.0)


def test_lag_withholds_exactly_that_much_recent_data_no_more_no_less():
    rng = np.random.default_rng(9)
    n = 8000
    ts = np.sort(rng.integers(0, 1_000_000, n)).astype(float)
    scores = rng.uniform(0, 1, n)
    buckets = np.array(["cold"] * n, dtype=object)
    starts = np.array([700_000.0])
    n_keep = {"cold": 10_000}  # large enough that the window is never the binding constraint
    lag = 50_000.0

    thr = rolling_window_thresholds(scores, buckets, ts, starts, n_keep, 0.1, ["cold"], lag=lag)[0, 0]
    visible = ts < (starts[0] - lag)
    expected = calibrate_threshold(scores[visible], 0.1)
    assert thr == expected
    # a label that arrived exactly inside the withheld window must not be used
    assert ts[visible].max() < starts[0] - lag


def test_moderate_lag_progressively_degrades_recovery_under_drift():
    rng = np.random.default_rng(10)
    n_cal, n_test = 5000, 20000
    ts = np.arange(n_cal + n_test, dtype=float)
    shift = np.concatenate([np.zeros(n_cal), np.linspace(0, 0.3, n_test)])
    scores = rng.uniform(0, 1, n_cal + n_test) + shift
    buckets = np.array(["cold"] * (n_cal + n_test), dtype=object)
    test_ts = ts[n_cal:]
    starts = np.quantile(test_ts, np.linspace(0, 1, 11)[:-1])
    chunk_span = (test_ts.max() - test_ts.min()) / 10

    # stay within lags small enough that every chunk still has SOME labeled
    # data (n_cal=5000 plus earlier chunks comfortably covers this range at
    # lag=0 and lag=chunk_span; 3*chunk_span already starts leaving the
    # earliest chunk with none, so it belongs to the degenerate regime below)
    covs = []
    for lag in (0.0, chunk_span):
        thr = rolling_window_thresholds(scores, buckets, ts, starts, {"cold": 1000}, 0.1, ["cold"], lag=lag)
        assert not np.isinf(thr).any()  # confirms we are in the "always has data" regime
        chunk = np.searchsorted(starts[1:], test_ts, side="right")
        covs.append((scores[n_cal:] <= thr[chunk, 0]).mean())

    static_cov = (scores[n_cal:] <= calibrate_threshold(scores[:n_cal], 0.1)).mean()
    assert covs[0] > covs[1]                        # monotone degradation as lag grows
    assert covs[0] > static_cov + 0.08              # no lag: clearly recovers (as already shown)
    assert covs[1] > static_cov                     # even under lag, still better than never recalibrating


def test_very_large_lag_produces_degenerate_infinite_thresholds_not_silent_recovery():
    # A naive read of "coverage converges back toward static M6" would be
    # WRONG at extreme lag: chunks with no labeled data yet fall back to an
    # infinite threshold (admit everything), which trivially covers 100% of
    # that chunk and INFLATES the naive coverage average -- masking failure
    # rather than reflecting genuine recovery. This must be surfaced
    # explicitly (e.g. by the evaluation script), not read off coverage alone.
    rng = np.random.default_rng(11)
    n_cal, n_test = 5000, 20000
    ts = np.arange(n_cal + n_test, dtype=float)
    scores = rng.uniform(0, 1, n_cal + n_test)
    buckets = np.array(["cold"] * (n_cal + n_test), dtype=object)
    test_ts = ts[n_cal:]
    starts = np.quantile(test_ts, np.linspace(0, 1, 11)[:-1])
    huge_lag = float(n_cal + n_test)  # larger than the entire calibration window

    thr = rolling_window_thresholds(scores, buckets, ts, starts, {"cold": 1000}, 0.1, ["cold"], lag=huge_lag)
    assert np.isinf(thr).all()  # every chunk has zero visible labels: fully degenerate, not "recovered"