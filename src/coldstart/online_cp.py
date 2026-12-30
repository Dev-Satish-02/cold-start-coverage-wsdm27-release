"""
Online recalibration for the item-coldness Mondrian method.

Even after recalibrating each coldness bucket on its most recent
calibration data (M6), MovieLens cold items stay below target (0.866,
user-clustered 95% interval about [0.864, 0.871]). A static threshold
fixed at the end of the calibration window cannot follow drift that
continues through a long test period. Both methods here keep updating
DURING the test period, using only labels revealed before each
prediction -- the setting a deployed system actually faces.

1. ROLLING M6 (rolling_window_thresholds): the test period is cut into
   chunks by time. Before chunk k, each bucket is recalibrated on its
   most recent n_keep[b] labeled examples with timestamp <= chunk_starts[k]
   - lag -- calibration-window examples plus test examples from earlier
   chunks, whose labels have arrived by then. n_keep[b] is M6's own window
   size, so the window keeps its length and simply slides forward. lag (in the
   same units as the timestamps -- seconds throughout this codebase) models
   feedback delay: with lag = 0, labels are visible as soon as their chunk
   ends; lag > 0 additionally withholds the most recent `lag` seconds of
   labels, continuously, not just at chunk boundaries, so it does not require
   re-choosing the number of chunks.

2. M6 + ACI (aci_bucketed): adaptive conformal inference (Gibbs &
   Candes, NeurIPS 2021), run separately in each bucket. Each bucket b
   keeps a working miscoverage level alpha_t[b], starting at alpha, and
   predicts with the conformal quantile of its base calibration scores
   at level alpha_t[b]. After each revealed label in bucket b:
       alpha_t[b] <- alpha_t[b] + gamma * (alpha - err_t),
   with err_t = 1 if the true item was missed, else 0. A miss lowers
   alpha_t (bigger sets next time); a hit raises it. Gibbs & Candes show
   the long-run average miscoverage converges to alpha for ANY
   sequence, with no exchangeability assumption -- the guarantee that
   fits drift. Conventions from their paper: alpha_t <= 0 gives an
   infinite threshold (include everything), alpha_t >= 1 an empty set.
   Labels are assumed to arrive right after each prediction (the
   standard ACI setting; optimistic about label delay, stated as such).
   gamma = 0 recovers static M6 exactly, which the tests check.

Only real-item labels update any bucket; UNK-labeled instances keep the
static pooled UNK threshold, exactly as in M2-M6.
"""

from __future__ import annotations

import math

import numpy as np

from coldstart.conformal import calibrate_threshold


def conformal_quantile_sorted(sorted_scores: np.ndarray, alpha: float) -> float:
    """
    Exact conformal quantile of PRE-SORTED scores at miscoverage level
    alpha -- identical to coldstart.conformal.calibrate_threshold for
    alpha in (0, 1), plus ACI's conventions outside that range:
    alpha <= 0 -> +inf, alpha >= 1 -> -inf.
    """
    n = len(sorted_scores)
    if alpha <= 0 or n == 0:
        return float("inf")
    if alpha >= 1:
        return float("-inf")
    k = int(math.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    if k < 1:
        return float("-inf")
    return float(sorted_scores[k - 1])


def rolling_window_thresholds(
    pool_scores: np.ndarray,
    pool_buckets: np.ndarray,
    pool_ts: np.ndarray,
    chunk_starts: np.ndarray,
    n_keep: dict,
    alpha: float,
    buckets: list,
    lag: float = 0.0,
) -> np.ndarray:
    """
    pool_*: every LABELED real-item example that could ever be used
    (calibration window plus the whole test period); the function itself
    enforces that chunk k only sees examples with timestamp < chunk_starts[k] - lag.

    lag: feedback delay, in the same units as pool_ts (seconds
    throughout this codebase). lag = 0 (default) reproduces the
    immediate-feedback assumption exactly. lag > 0 withholds the most
    recent `lag` seconds of labels from every chunk's recalibration --
    e.g. lag = 7 * 86400 for a one-week delay. Must be >= 0; a negative
    lag would let a chunk see labels from its own future.

    Returns (n_chunks, len(buckets)) thresholds; row k is used for every
    test instance in chunk k. A bucket with no labeled example before a
    chunk gets +inf (include all its candidates: the only valid choice
    without data).
    """
    if lag < 0:
        raise ValueError("lag must be >= 0 (a negative lag would reveal future labels)")
    out = np.empty((len(chunk_starts), len(buckets)), dtype=np.float64)
    for j, b in enumerate(buckets):
        m = pool_buckets == b
        order = np.argsort(pool_ts[m], kind="mergesort")
        ts_b = pool_ts[m][order]
        sc_b = pool_scores[m][order]
        keep = max(1, int(n_keep[b]))
        for k, start in enumerate(chunk_starts):
            end = int(np.searchsorted(ts_b, start - lag, side="left"))  # strictly before the delayed cutoff
            window = sc_b[max(0, end - keep):end]
            out[k, j] = calibrate_threshold(window, alpha) if len(window) else float("inf")
    return out


def aci_bucketed(
    base_scores: dict,
    test_scores: np.ndarray,
    test_buckets: np.ndarray,
    is_real: np.ndarray,
    alpha: float,
    gamma: float,
    buckets: list,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Runs per-bucket ACI over test instances IN THE ORDER GIVEN (callers
    pass them sorted by time).

    base_scores: {bucket: calibration scores defining that bucket's
    quantile function -- M6's recent window}.

    Returns:
      thr_all: (n, len(buckets)) the threshold of EVERY bucket at the
        moment instance i is predicted (needed for exact set sizes,
        since a set contains candidates from every bucket);
      thr_own: (n,) the threshold of instance i's own bucket (for its
        coverage indicator); +nan for UNK-labeled instances;
      final_alpha: {bucket: alpha_t at the end}.
    """
    sorted_base = {b: np.sort(np.asarray(base_scores.get(b, np.array([])), dtype=np.float64)) for b in buckets}
    col = {b: j for j, b in enumerate(buckets)}
    a_t = {b: alpha for b in buckets}
    current = np.array([conformal_quantile_sorted(sorted_base[b], alpha) for b in buckets])

    n = len(test_scores)
    thr_all = np.empty((n, len(buckets)), dtype=np.float64)
    thr_own = np.full(n, np.nan)
    for i in range(n):
        thr_all[i] = current
        if not is_real[i]:
            continue
        b = test_buckets[i]
        j = col.get(b)
        if j is None:
            continue
        q = current[j]
        thr_own[i] = q
        err = 1.0 if test_scores[i] > q else 0.0
        a_t[b] += gamma * (alpha - err)
        current[j] = conformal_quantile_sorted(sorted_base[b], a_t[b])
    return thr_all, thr_own, dict(a_t)