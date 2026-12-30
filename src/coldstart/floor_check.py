"""
Empirical check of the "uninformative model forces a large set" floor bound.

PROPOSITION (uninformative floor). Restrict to test instances whose
true label y falls in bucket b (here: "cold"). Let N_b(t) be the
number of distinct bucket-b candidates available at time t. Suppose
the true item's rank within the model's own bucket-b probability
ordering is, in aggregate over such instances, uniformly distributed
on {1, ..., N_b(t)} -- a precise formalization of "the model has no
discriminative signal among bucket-b candidates". Because a Mondrian/
APS threshold is the smallest value covering a (1-alpha) fraction of
calibration examples, and a uniform-rank true item is equally likely
to sit anywhere in that ordering, the threshold is FORCED to admit at
least the top ceil((1-alpha) * N_b) candidates -- a smaller set would
leave more than an alpha fraction of true items uncovered by
construction. Up to the usual O(1/n) finite-sample correction between
calibration and test, this gives

    E[ |C(h) intersect bucket b| ]  >=  (1 - alpha) * E[N_b(t)] - o(1)

This module tests the PREMISE (is the true item's rank actually close
to uniform?) and the CONSEQUENCE (does the observed bucket-b set size
sit near this floor?) directly against real evaluation data. If both
hold, the large observed set sizes are the forced, correct consequence
of validity given what the model currently knows -- not a symptom of
a poorly chosen calibration procedure. If the rank distribution is
NOT close to uniform (real signal exists, just not enough to move the
Mondrian threshold), that is itself informative: it says a sharper
per-item score (e.g. content-based) has room to help.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from coldstart.set_size import aps_scores_all_candidates, scores_in_item_order


@dataclass
class FloorCheckResult:
    n_instances: int
    mean_n_bucket: float  # E[N_b(t)]: mean number of distinct bucket-b candidates available
    floor_size: float  # (1 - alpha) * mean_n_bucket: the theoretical floor
    observed_bucket_set_size: float  # E[|C(h) intersect bucket b|]: actual mean
    ranks: np.ndarray  # (n_instances,) true item's 0-indexed rank among bucket-b candidates
    ks_statistic: float  # Kolmogorov-Smirnov distance of the rank distribution from Uniform{0,...,N_b-1}
    ks_pvalue: float


def rank_within_bucket(probs: torch.Tensor, true_idx: torch.Tensor, bucket_mask: torch.Tensor) -> torch.Tensor:
    """
    For each row, the true item's 0-indexed rank (0 = highest
    probability) among candidates where bucket_mask is True for that
    row. Requires true_idx itself to be inside the bucket for every
    row (callers should pre-filter to bucket-b true labels).

    probs: (B, V). true_idx: (B,). bucket_mask: (B, V) bool, True for
    candidates that belong to bucket b at that row's timestamp.
    """
    true_p = probs.gather(1, true_idx.unsqueeze(1))  # (B, 1)
    higher = (probs > true_p) & bucket_mask
    return higher.sum(dim=1)


def uniform_ks_test(ranks: np.ndarray, n_candidates: np.ndarray) -> tuple[float, float]:
    """
    Two-sample-style KS distance between the observed ranks (each
    normalized to [0, 1) by its own row's N_b(t), since N_b varies
    across instances) and Uniform[0, 1). Returns (statistic, p-value)
    via scipy if available, else (statistic, nan).
    """
    normalized = ranks / np.maximum(n_candidates, 1)
    normalized = np.sort(normalized)
    n = len(normalized)
    if n == 0:
        return float("nan"), float("nan")
    ecdf = np.arange(1, n + 1) / n
    d_plus = np.max(ecdf - normalized)
    d_minus = np.max(normalized - np.arange(0, n) / n)
    stat = float(max(d_plus, d_minus))
    try:
        from scipy.stats import kstest

        _, pvalue = kstest(normalized, "uniform")
        pvalue = float(pvalue)
    except ImportError:
        pvalue = float("nan")
    return stat, pvalue


@torch.no_grad()
def floor_check(
    model,
    hist_matrix: torch.Tensor,  # (N, maxlen), rows with a REAL bucket-b true label only
    target_idx: torch.Tensor,  # (N,)
    bucket_of_candidate: torch.Tensor,  # (N, V) bool -- True where candidate j is in bucket b at row i's time
    q_hat_bucket: float,  # the calibrated threshold for bucket b (e.g. M6's cold threshold)
    alpha: float,
    device: torch.device,
    batch_size: int = 128,
    mask_fn=None,  # optional: coldstart.conformal._masked_softmax-style PAD masking on logits
) -> FloorCheckResult:
    n = hist_matrix.shape[0]
    n_bucket = np.empty(n, dtype=np.int64)
    n_included = np.empty(n, dtype=np.int64)
    ranks = np.empty(n, dtype=np.int64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        hist = hist_matrix[start:end].to(device)
        tgt = target_idx[start:end].to(device)
        bmask = bucket_of_candidate[start:end].to(device)

        logits = model.score_all_items(hist)
        probs = mask_fn(logits) if mask_fn is not None else torch.softmax(logits, dim=-1)

        n_bucket[start:end] = bmask.sum(dim=1).cpu().numpy()
        s_sorted, order = aps_scores_all_candidates(probs)
        s_item = scores_in_item_order(s_sorted, order)
        included = (s_item <= q_hat_bucket) & bmask
        n_included[start:end] = included.sum(dim=1).cpu().numpy()
        ranks[start:end] = rank_within_bucket(probs, tgt, bmask).cpu().numpy()

    ks_stat, ks_p = uniform_ks_test(ranks.astype(np.float64), n_bucket.astype(np.float64))
    mean_n = float(n_bucket.mean())
    return FloorCheckResult(
        n_instances=n,
        mean_n_bucket=mean_n,
        floor_size=(1 - alpha) * mean_n,
        observed_bucket_set_size=float(n_included.mean()),
        ranks=ranks,
        ks_statistic=ks_stat,
        ks_pvalue=ks_p,
    )