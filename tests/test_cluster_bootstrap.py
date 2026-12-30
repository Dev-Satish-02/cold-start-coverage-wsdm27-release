"""
Correctness tests for coldstart.cluster_bootstrap. Run with:
    pip install pytest
    pytest -q tests/

Two scenarios:
  1. REAL WITHIN-USER CORRELATION (a beta-binomial / random-effects
     structure: each user has their own true coverage probability p_u
     drawn from a Beta distribution, and that user's instances are
     Bernoulli(p_u), so instances from the SAME user are correlated,
     instances from DIFFERENT users are not). Repeated over many
     independent simulated "worlds": the cluster-bootstrap interval
     should contain the true population mean close to its nominal 95%
     of the time; the naive (iid) interval, which ignores the
     between-user variance component, should be visibly too narrow and
     should undercover the true value more often than nominal.
  2. NO CORRELATION (one instance per user, i.e. genuinely iid). The
     two methods should give near-identical interval widths -- the
     cluster correction should not manufacture extra uncertainty when
     there is none to find.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.cluster_bootstrap import cluster_bootstrap_ci, naive_binomial_ci  # noqa: E402


def _beta_binomial_world(rng, n_users=250, instances_per_user=12, alpha=8.0, beta=2.0):
    """Returns (covered, user_ids, true_population_mean) for one simulated world."""
    p_u = rng.beta(alpha, beta, n_users)  # each user's own true coverage probability
    user_ids = np.repeat(np.arange(n_users), instances_per_user)
    covered = rng.random(n_users * instances_per_user) < np.repeat(p_u, instances_per_user)
    true_mean = alpha / (alpha + beta)  # E[p_u] under Beta(alpha, beta)
    return covered.astype(np.float64), user_ids, true_mean


def test_cluster_bootstrap_interval_wider_than_naive_under_real_correlation():
    rng = np.random.default_rng(0)
    covered, user_ids, _ = _beta_binomial_world(rng)

    naive = naive_binomial_ci(covered)
    clustered = cluster_bootstrap_ci(covered, user_ids, n_boot=1000, seed=1)

    naive_width = naive.ci_upper - naive.ci_lower
    clustered_width = clustered.ci_upper - clustered.ci_lower
    # Analytically, this Beta(8,2)/n=250/m=12 design has a true clustered-
    # to-naive variance ratio of ~1.42x (between-user variance term
    # dominates); 1.2x is a safe margin below that, robust to single-draw
    # bootstrap noise, while still requiring a clearly meaningful gap.
    assert clustered_width > naive_width * 1.2
    assert clustered.n_clusters == 250


def test_cluster_bootstrap_achieves_nominal_coverage_of_true_mean():
    # Gold-standard CI check: repeat the whole experiment many times and
    # verify the interval actually contains the true parameter about
    # 95% of the time -- not just that it's "wider" in one draw.
    n_worlds = 200
    hits_clustered, hits_naive = 0, 0
    for w in range(n_worlds):
        rng = np.random.default_rng(1000 + w)
        covered, user_ids, true_mean = _beta_binomial_world(rng)
        clustered = cluster_bootstrap_ci(covered, user_ids, n_boot=300, seed=w)
        naive = naive_binomial_ci(covered)
        hits_clustered += clustered.ci_lower <= true_mean <= clustered.ci_upper
        hits_naive += naive.ci_lower <= true_mean <= naive.ci_upper

    clustered_rate = hits_clustered / n_worlds
    naive_rate = hits_naive / n_worlds
    # clustered should be close to nominal 95% (allow Monte Carlo slack)
    assert clustered_rate >= 0.88
    # naive should be MEASURABLY worse -- it ignores a real variance component
    assert naive_rate < clustered_rate - 0.05


def test_no_spurious_widening_when_there_is_no_clustering():
    rng = np.random.default_rng(2)
    n = 5000
    p = 0.85
    covered = (rng.random(n) < p).astype(np.float64)
    user_ids = np.arange(n)  # one instance per user -- genuinely iid, no clustering at all

    naive = naive_binomial_ci(covered)
    clustered = cluster_bootstrap_ci(covered, user_ids, n_boot=1000, seed=3)

    naive_width = naive.ci_upper - naive.ci_lower
    clustered_width = clustered.ci_upper - clustered.ci_lower
    # widths should be close -- no manufactured extra uncertainty
    assert abs(clustered_width - naive_width) / naive_width < 0.25


def test_point_estimate_matches_raw_mean():
    rng = np.random.default_rng(4)
    covered, user_ids, _ = _beta_binomial_world(rng)
    result = cluster_bootstrap_ci(covered, user_ids, n_boot=200, seed=5)
    assert abs(result.point_estimate - covered.mean()) < 1e-12


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))