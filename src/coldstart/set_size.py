"""
Exact prediction-set sizes for label-conditional conformal methods.

Applying the true label's threshold to every candidate does not give
the set a deployed system would produce when the threshold depends on a
property of the candidate item (item-coldness Mondrian, weighting,
Mondrian + recency, or a separate UNK threshold). A deployed system
does not know the true item and applies each candidate's own
threshold. Coverage is unaffected by this; set sizes are not.

Here each candidate j is compared against the threshold of j's OWN
group at the prediction time:

    C(h, t) = { j : s(h, j) <= q_hat[g(j, t)] }

which needs, for every sampled test instance, (a) the APS score of
every candidate and (b) every candidate item's coldness at that
instance's timestamp. Both are computed here without ever
materializing (n_instances x vocab_size) in memory at once.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch


def aps_scores_all_candidates(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    APS score of every candidate, in descending-probability order.

    probs: (B, V) probabilities (PAD already masked to 0).
    Returns (s_sorted, order): order[b, k] is the item at rank k for
    row b, and s_sorted[b, k] = sum of p over all items with
    p >= p[order[b, k]] -- identical to the definition used for the
    true label in coldstart.conformal.batched_nonconformity_scores
    (ties included: every item in a tie group gets the cumulative mass
    through the END of its group, via a reverse cummin over group ends).
    Computed in float64 for summation accuracy over large catalogs.
    """
    p = probs.double()
    sorted_p, order = torch.sort(p, dim=1, descending=True)
    cum = torch.cumsum(sorted_p, dim=1)
    group_end = torch.ones_like(sorted_p, dtype=torch.bool)
    group_end[:, :-1] = sorted_p[:, :-1] != sorted_p[:, 1:]
    masked = torch.where(group_end, cum, torch.full_like(cum, float("inf")))
    s_sorted = torch.flip(torch.cummin(torch.flip(masked, dims=[1]), dim=1).values, dims=[1])
    return s_sorted, order


def scores_in_item_order(s_sorted: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    """Inverse of the sort: s[b, j] = APS score of item j for row b."""
    s = torch.empty_like(s_sorted)
    s.scatter_(1, order, s_sorted)
    return s


def set_sizes(s_sorted: torch.Tensor, order: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
    """
    thresholds: (B, V) float64 in ORIGINAL item order -- one threshold
    per candidate (use -inf for PAD so it is never counted).
    Returns (B,) number of candidates j with s(h, j) <= threshold[j].
    """
    thr_sorted = torch.gather(thresholds, 1, order)
    return (s_sorted <= thr_sorted).sum(dim=1)


def coldness_snapshots(
    event_ts_sorted: np.ndarray,
    event_item_sorted: np.ndarray,
    query_ts: np.ndarray,
    vocab_size: int,
    chunk_size: int = 256,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    For each query time t, the number of events per vocabulary index
    with timestamp STRICTLY before t (the same "strictly prior"
    convention as coldstart.splits.add_running_coldness).

    event_ts_sorted / event_item_sorted: every interaction in the full
    timeline (train + calib + test), sorted by timestamp, items already
    mapped to vocabulary indices.

    Yields (query_positions, counts) chunks: counts[k, j] is item j's
    count at time query_ts[query_positions[k]]. Queries are served in
    time order with one running counter, so total work is one pass over
    the events plus one row copy per query.
    """
    cutoff = np.searchsorted(event_ts_sorted, query_ts, side="left")
    q_order = np.argsort(cutoff, kind="mergesort")
    counts = np.zeros(vocab_size, dtype=np.int32)
    ptr = 0
    for start in range(0, len(q_order), chunk_size):
        positions = q_order[start:start + chunk_size]
        buf = np.empty((len(positions), vocab_size), dtype=np.int32)
        for k, qi in enumerate(positions):
            c = cutoff[qi]
            if c > ptr:
                np.add.at(counts, event_item_sorted[ptr:c], 1)
                ptr = c
            buf[k] = counts
        yield positions, buf


def bucket_index_right_closed(values: torch.Tensor, inner_edges: torch.Tensor) -> torch.Tensor:
    """
    Index i with inner_edges[i-1] < v <= inner_edges[i] -- matches
    pd.cut(..., right=True) in coldstart.splits (cold=0, medium=1,
    warm=2 for the default three buckets).
    """
    return torch.bucketize(values, inner_edges, right=False)


def bin_index_left_closed(values: torch.Tensor, inner_edges: torch.Tensor, n_bins: int) -> torch.Tensor:
    """
    Index i with inner_edges[i-1] <= v < inner_edges[i] -- matches
    np.digitize(v, inner_edges) in coldstart.weighted_conformal.
    """
    return torch.bucketize(values, inner_edges, right=True).clamp_(0, n_bins - 1)


@torch.no_grad()
def batched_aps_exact(model, hist_matrix: torch.Tensor, target_idx: torch.Tensor,
                      device: torch.device, batch_size: int = 512) -> np.ndarray:
    """
    APS score of each (history, true item) pair computed with EXACTLY the
    routine used for candidate sets (aps_scores_all_candidates: float64,
    sorted cumulative sum, explicit tie groups).

    coldstart.conformal.batched_nonconformity_scores sums in float32
    without sorting. Its values differ from the set routine's by up to
    ~1.4e-7. That is harmless except at score ATOMS -- zero-shot users all
    share one prediction, so thousands of rows share one score -- where a
    threshold equal to the atom lets that noise decide inclusion for the
    whole atom. Using one routine for calibration, test and
    candidates avoids this.
    """
    from coldstart.conformal import _masked_softmax

    model.eval()
    n = hist_matrix.shape[0]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        probs = _masked_softmax(model.score_all_items(hist_matrix[start:end].to(device)))
        s_sorted, order = aps_scores_all_candidates(probs)
        s_item = scores_in_item_order(s_sorted, order)
        out[start:end] = s_item.gather(1, target_idx[start:end].to(device).unsqueeze(1)).squeeze(1).cpu().numpy()
    return out