"""
RAPS scores and true-item rank statistics.

RAPS (Angelopoulos, Bates, Malik & Jordan, "Uncertainty Sets for Image
Classifiers using Conformal Prediction", ICLR 2021) regularizes APS to
shrink oversized sets: an item's score is its APS score plus a penalty
that grows with its rank beyond k_reg,

    s_RAPS(h, y) = s_APS(h, y) + lambda * max(0, m(h, y) - k_reg),

where m(h, y) = #{j : p(j | h) >= p(y | h)} is y's rank counted to the
END of its tie group -- the same tie convention as our exact APS, so
lambda = 0 reproduces APS bit for bit (checked in the tests). We use the
non-randomized version, as for APS.

Motivation: the per-bucket price of cold-item
coverage could be an artifact of APS's tendency to build large sets.
RAPS is the standard remedy. The floor analysis (coldstart.floor_check)
predicts it cannot help where sets already sit at the forced floor
(Amazon, ratio 0.99) but might where they sit well below it (MovieLens,
0.35); this module tests that.

Because the penalty depends only on m, one scoring pass that records
each true item's exact APS score and m serves EVERY lambda in closed
form (raps_from_stats); only the per-candidate set-size computation
needs the full score vector (raps_scores_all_candidates).

The same pass records r(h, y) = #{j : p(j | h) > p(y | h)} + 1, the
true item's rank in a fixed top-K list.
"""

from __future__ import annotations

import numpy as np
import torch

from coldstart.set_size import aps_scores_all_candidates, scores_in_item_order


def group_end_positions(sorted_p: torch.Tensor) -> torch.Tensor:
    """
    For probabilities sorted descending, the 1-indexed position of the
    END of each entry's tie group -- i.e. m for the item at that sorted
    position. float64 output (for arithmetic with lambda).
    """
    b, v = sorted_p.shape
    pos = torch.arange(1, v + 1, device=sorted_p.device, dtype=torch.float64).expand(b, v)
    group_end = torch.ones_like(sorted_p, dtype=torch.bool)
    group_end[:, :-1] = sorted_p[:, :-1] != sorted_p[:, 1:]
    masked = torch.where(group_end, pos, torch.full_like(pos, float("inf")))
    return torch.flip(torch.cummin(torch.flip(masked, dims=[1]), dim=1).values, dims=[1])


def raps_scores_all_candidates(probs: torch.Tensor, lam: float, k_reg: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(s_sorted, order) exactly like aps_scores_all_candidates, with the
    RAPS penalty added. The penalty is non-decreasing along the sorted
    order, so s_sorted stays non-decreasing and set_sizes() applies as is."""
    s_sorted, order = aps_scores_all_candidates(probs)
    if lam == 0:
        return s_sorted, order
    sorted_p = torch.gather(probs.double(), 1, order)
    m = group_end_positions(sorted_p)
    return s_sorted + lam * torch.clamp(m - k_reg, min=0), order


def raps_from_stats(aps: np.ndarray, m: np.ndarray, lam: float, k_reg: int) -> np.ndarray:
    """True-label RAPS scores from the per-instance (APS score, m) pair."""
    return aps + lam * np.maximum(0.0, m - k_reg)


@torch.no_grad()
def batched_score_and_rank_stats(model, hist_matrix: torch.Tensor, target_idx: torch.Tensor,
                                 device: torch.device, batch_size: int = 512, mask_fn=None):
    """
    One pass over (history, true item) pairs. Returns three (N,) arrays:
      aps -- exact tie-aware APS score (identical to set_size.batched_aps_exact)
      m   -- #{j : p_j >= p_y}: rank to the end of the tie group (RAPS)
      r   -- #{j : p_j >  p_y} + 1: rank in a fixed top-K list
    """
    model.eval()
    n = hist_matrix.shape[0]
    aps = np.empty(n, dtype=np.float64)
    m = np.empty(n, dtype=np.int64)
    r = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        logits = model.score_all_items(hist_matrix[start:end].to(device))
        probs = mask_fn(logits) if mask_fn is not None else torch.softmax(logits, dim=-1)
        tgt = target_idx[start:end].to(device).unsqueeze(1)
        s_sorted, order = aps_scores_all_candidates(probs)
        aps[start:end] = scores_in_item_order(s_sorted, order).gather(1, tgt).squeeze(1).cpu().numpy()
        p_true = probs.gather(1, tgt)
        m[start:end] = (probs >= p_true).sum(dim=1).cpu().numpy()
        r[start:end] = ((probs > p_true).sum(dim=1) + 1).cpu().numpy()
    return aps, m, r
