"""
Tests for coldstart.abstention. Run with:
    pytest -q tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.abstention import (  # noqa: E402
    abstained_buckets,
    bucket_share,
    fallback_hit_rates,
    informativeness,
    set_size_after_abstention,
)


def _norm_ranks(rng, n_inst, n_bucket, kind):
    """Within-bucket ranks r in {1..N}, normalized to u = r / N."""
    if kind == "uniform":
        r = rng.integers(1, n_bucket + 1, n_inst)
    elif kind == "informative":
        r = np.minimum(1 + rng.geometric(20 / n_bucket, n_inst), n_bucket)  # true item near the top
    elif kind == "anti":
        r = n_bucket + 1 - np.minimum(1 + rng.geometric(20 / n_bucket, n_inst), n_bucket)  # near the bottom
    return r / n_bucket


def test_random_ranking_has_zero_informativeness_and_is_abstained():
    rng = np.random.default_rng(0)
    info = informativeness(_norm_ranks(rng, 20000, 5000, "uniform"), 0.1)
    assert abs(info["kappa"]) < 0.02 and abs(info["ratio_to_uniform"] - 1) < 0.02
    assert abs(info["median_norm_rank"] - 0.5) < 0.02
    assert abstained_buckets({"cold": info["kappa"]}, 0.1) == ["cold"]


def test_informative_ranking_is_kept():
    rng = np.random.default_rng(1)
    info = informativeness(_norm_ranks(rng, 20000, 5000, "informative"), 0.1)
    # rank ~ 1 + Geometric(p = 20/5000): its 90% quantile is about ln(10)/p = 576, i.e. 11.5% of
    # the bucket, so kappa = 1 - 0.115/0.9 = 0.87 analytically
    assert abs(info["kappa"] - 0.872) < 0.02
    assert abstained_buckets({"cold": info["kappa"]}, 0.1) == []


def test_worse_than_random_ranking_has_negative_kappa_and_is_abstained():
    rng = np.random.default_rng(2)
    info = informativeness(_norm_ranks(rng, 20000, 5000, "anti"), 0.1)
    assert info["kappa"] < 0
    assert abstained_buckets({"cold": info["kappa"]}, 0.1) == ["cold"]


def test_list_fraction_is_the_exact_order_statistic():
    u = np.arange(1, 101) / 100.0  # 0.01 .. 1.00
    info = informativeness(u, 0.1)
    assert info["list_fraction"] == float(np.quantile(u, 0.9, method="higher"))
    with pytest.raises(ValueError):
        informativeness(np.array([0.0, 0.5]), 0.1)  # a rank of 0 is impossible (ranks start at 1)
    assert informativeness(np.array([]), 0.1) is None


def test_no_evidence_means_no_abstention():
    assert abstained_buckets({"cold": None, "warm": 0.5, "medium": 0.05}, 0.1) == ["medium"]


def test_set_size_after_abstention_removes_only_abstained_buckets():
    size = np.array([100, 50, 10])
    incl = {"cold": np.array([80, 30, 0]), "medium": np.array([15, 15, 5]), "warm": np.array([4, 4, 4])}
    # the remaining 1 per row is a special candidate (e.g. UNK) outside every bucket: never removed
    np.testing.assert_array_equal(set_size_after_abstention(size, incl, ["cold"]), [20, 20, 10])
    np.testing.assert_array_equal(set_size_after_abstention(size, incl, ["cold", "medium"]), [5, 5, 5])
    np.testing.assert_array_equal(set_size_after_abstention(size, incl, []), size)
    with pytest.raises(ValueError):
        set_size_after_abstention(np.array([10]), {"cold": np.array([11])}, ["cold"])


def test_fallback_matches_random_list_when_ranking_is_random():
    rng = np.random.default_rng(3)
    n = np.full(40000, 1000)
    r = rng.integers(1, 1001, 40000)
    out = fallback_hit_rates(r, n, [10, 100])
    for e in ("10", "100"):
        assert abs(out[e]["hit_rate"] - out[e]["random_list_rate"]) < 0.01
    assert abs(out["100"]["random_list_rate"] - 0.1) < 1e-12


def test_fallback_beats_random_list_when_ranking_is_informative():
    rng = np.random.default_rng(4)
    n = np.full(20000, 1000)
    r = np.minimum(1 + rng.geometric(0.05, 20000), 1000)
    out = fallback_hit_rates(r, n, [10])
    assert out["10"]["hit_rate"] > 10 * out["10"]["random_list_rate"]


def test_small_uninformative_bucket_is_not_abstained_when_share_is_required():
    # a tiny, popular, uninformative bucket should not be abstained on when its share is small
    kappa = {"cold": 0.01, "warm": 0.03, "medium": 0.4}
    share = {"cold": 0.70, "warm": 0.0004, "medium": 0.1}
    assert abstained_buckets(kappa, 0.1) == ["cold", "warm"]                       # kappa alone: abstains on both
    assert abstained_buckets(kappa, 0.1, share, min_share=0.05) == ["cold"]        # with the share condition: cold only
    assert abstained_buckets(kappa, 0.1, None, min_share=0.05) == []               # no share evidence -> no abstention


def test_bucket_share_arithmetic():
    assert bucket_share(0.9, 1000.0, 10000) == 0.09


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
