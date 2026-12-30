"""
Bucket-level abstention for conformal recommendation (a system with no
discriminative capacity for some items can abstain or fall back instead
of returning most of the catalog).

Bucket-level, not instance-level: the tempting rule "abstain when
this instance's set is too large" selects instances by their own set
size, which breaks the conformal guarantee: coverage among the kept
instances is no longer controlled. Here the decision is made once per
coldness bucket, from calibration-window data only, before any test
instance is seen. Candidates from an abstained bucket are removed from
every set and handed to a fallback channel; every kept bucket keeps
exactly its M6 threshold, so its per-bucket Mondrian guarantee is
untouched. The claim becomes precise: guaranteed for the kept buckets,
explicitly not for the abstained ones.

The trigger: informativeness kappa_b. For instances whose true item is
in bucket b, let r_i be the true item's rank among bucket-b candidates
(#{bucket-b candidates with higher probability} + 1) and N_i the number
of bucket-b candidates at that time. With u_i = r_i / N_i,

    c_b     = Quantile_{1-alpha}(u_i)     smallest list FRACTION of the
                                          bucket covering a 1-alpha share
                                          of its true items (per instance,
                                          top ceil(c_b * N_i) of the bucket)
    ratio_b = c_b / (1 - alpha)           1 for a model ranking at random
                                          (u uniform), -> 0 as it improves
    kappa_b = 1 - ratio_b                 share of the bucket even a perfect
                                          use of the ranking saves

kappa_b needs no calibrated threshold -- only the model's ranking -- and
is the threshold-free analogue of the paper's floor ratio (Eq. 3):
both equal 1 (kappa = 0) exactly when the rank is uniform. kappa can be
negative (a ranking worse than random).

Which data. The decision uses the most recent 20% of the calibration
window, the data closest to the test period. Informativeness is not
stationary: as time passes, the pool of candidates in a bucket changes
(e.g. old items the model has learned to score low accumulate), so a
bucket's kappa can jump between early and late calibration data. The
most recent slice overlaps the recent windows that set M6's final
thresholds; this does not affect validity for kept buckets (abstention
never changes their thresholds, and their test coverage is reported
directly). The script also reports kappa on the earlier 80% of the
window as a stability check. In deployment the decision, like the
thresholds, should be re-evaluated periodically.

The decision needs a second condition. Abstaining trades guarantee
scope for set size, so it is only worthwhile when a bucket BOTH carries
no usable information (kappa_b < iota) AND would occupy a material part
of every set:

    share_b = c_b * E[N_b] / n_candidates  >=  min_share

(share_b is the bucket's expected contribution to a set that covers a
1-alpha share of its items, as a fraction of the catalog). Without it, a
small uninformative bucket -- e.g. a handful of very popular items --
would be abstained on for almost no size gain while removing the
guarantee from the many labels it attracts. The default is min_share = 0.05.
"""

from __future__ import annotations

import numpy as np


def informativeness(norm_ranks: np.ndarray, alpha: float) -> dict | None:
    """kappa and its ingredients from normalized within-bucket ranks u = r / N in (0, 1]."""
    u = np.asarray(norm_ranks, dtype=np.float64)
    if len(u) == 0:
        return None
    if np.any(u <= 0) or np.any(u > 1):
        raise ValueError("normalized ranks must lie in (0, 1]")
    c = float(np.quantile(u, 1 - alpha, method="higher"))
    ratio = c / (1 - alpha)
    return {"n": int(len(u)), "list_fraction": c, "ratio_to_uniform": ratio, "kappa": 1.0 - ratio,
            "median_norm_rank": float(np.median(u))}


def abstained_buckets(kappa: dict, iota: float, share: dict | None = None, min_share: float = 0.0) -> list:
    """Buckets with kappa_b < iota AND share_b >= min_share (see module
    docstring). A bucket with no decision data (kappa or share None) is NOT
    abstained on: abstention needs evidence that the model is uninformative,
    not an absence of evidence."""
    out = []
    for b, k in kappa.items():
        if k is None or k >= iota:
            continue
        if min_share > 0:
            sh = None if share is None else share.get(b)
            if sh is None or sh < min_share:
                continue
        out.append(b)
    return sorted(out)


def bucket_share(list_fraction: float, mean_bucket_size: float, n_candidates: int) -> float:
    """share_b = c_b * E[N_b] / n_candidates: the bucket's expected contribution to
    a set covering a 1-alpha share of its items, as a fraction of the catalog."""
    return float(list_fraction * mean_bucket_size / n_candidates)


def set_size_after_abstention(size_total: np.ndarray, incl_by_bucket: dict, abstained: list) -> np.ndarray:
    """|C| minus the candidates of abstained buckets it contained. Kept
    buckets' candidates, and any special candidates outside the buckets
    (e.g. the ID model's UNK token), are untouched."""
    out = np.asarray(size_total, dtype=np.int64).copy()
    for b in abstained:
        out -= np.asarray(incl_by_bucket[b], dtype=np.int64)
    if np.any(out < 0):
        raise ValueError("abstention removed more candidates than the set held")
    return out


def fallback_hit_rates(ranks: np.ndarray, n_bucket: np.ndarray, list_sizes: list) -> dict:
    """For true items in an abstained bucket: how often a fallback list of
    the model's top-E candidates WITHIN that bucket contains the true
    item, against the rate for a random list of the same length."""
    r = np.asarray(ranks, dtype=np.float64)
    n = np.asarray(n_bucket, dtype=np.float64)
    out = {}
    for e in list_sizes:
        out[str(e)] = {"hit_rate": float(np.mean(r <= e)),
                       "random_list_rate": float(np.mean(np.minimum(e, n) / np.maximum(n, 1)))}
    return out
