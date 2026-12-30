"""
User-clustered bootstrap confidence intervals for coverage.

Binomial 95% intervals treat every test instance as an independent
Bernoulli draw. They are not: several instances can belong to the same
user, and a user's own instances are correlated -- if the model is
systematically better or worse for a particular user (because of who
they are, what they watch, how predictable their taste is), that
user's instances tend to succeed or fail together. Treating them as
independent understates the true uncertainty.

Method: a cluster (block) bootstrap over USERS, not instances. Each
bootstrap replicate resamples users with replacement (not individual
rows), and for every sampled user includes ALL of that user's
instances together, preserving whatever within-user correlation exists
in the real data. The coverage statistic is recomputed on each
replicate; the 2.5th/97.5th percentiles of that empirical distribution
give a 95% interval that reflects the actual clustering structure,
rather than assuming independence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BootstrapCI:
    point_estimate: float
    ci_lower: float
    ci_upper: float
    se: float  # bootstrap standard error (std of the replicate statistics)
    n_instances: int
    n_clusters: int  # number of distinct users
    n_boot: int


def naive_binomial_ci(covered: np.ndarray, confidence: float = 0.95) -> BootstrapCI:
    """
    The interval implicitly used when treating every instance as an
    independent Bernoulli draw: point_estimate +/- z * sqrt(p(1-p)/n).
    The comparison baseline; too narrow when instances of the same user are
    correlated.
    """
    n = len(covered)
    p = float(covered.mean())
    z = 1.959963984540054  # 97.5th percentile of a standard normal, for a 95% interval
    if confidence != 0.95:
        from scipy.stats import norm

        z = float(norm.ppf(1 - (1 - confidence) / 2))
    se = np.sqrt(p * (1 - p) / n) if n > 0 else float("nan")
    return BootstrapCI(p, p - z * se, p + z * se, float(se), n, n, 0)


def cluster_bootstrap_ci(
    covered: np.ndarray,
    user_ids: np.ndarray,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """
    Resamples distinct users with replacement, n_boot times; each
    replicate's statistic is the coverage over the (multiset) union of
    all instances belonging to the sampled users. Returns the
    percentile interval of the replicate distribution.

    Vectorized via a precomputed per-user (sum, count) so each
    replicate is O(n_unique_users) rather than re-scanning `covered`.
    """
    order = np.argsort(user_ids, kind="mergesort")
    sorted_users = user_ids[order]
    sorted_covered = covered[order].astype(np.float64)
    unique_users, start_idx, counts = np.unique(sorted_users, return_index=True, return_counts=True)
    sums = np.add.reduceat(sorted_covered, start_idx)
    n_unique = len(unique_users)

    rng = np.random.default_rng(seed)
    replicate_stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picks = rng.integers(0, n_unique, size=n_unique)
        replicate_stats[b] = sums[picks].sum() / counts[picks].sum()

    lo_q, hi_q = (1 - confidence) / 2, 1 - (1 - confidence) / 2
    return BootstrapCI(
        point_estimate=float(covered.mean()),
        ci_lower=float(np.quantile(replicate_stats, lo_q)),
        ci_upper=float(np.quantile(replicate_stats, hi_q)),
        se=float(replicate_stats.std(ddof=1)),
        n_instances=len(covered),
        n_clusters=n_unique,
        n_boot=n_boot,
    )