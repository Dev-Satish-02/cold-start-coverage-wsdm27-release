"""
Split conformal prediction over the full item catalog (next-item
"classification" framing): given a frozen SASRec model, calibrate a
threshold on calib_df so that, marginally over the calibration
distribution, the true next item falls inside the produced prediction
set with probability >= 1 - alpha. Then apply the SAME frozen
threshold to test_df and measure whether that guarantee actually holds
-- marginally, and conditioned on user/item coldness bucket.

Nonconformity score: the APS ("adaptive prediction sets", Romano,
Sesia & Candes 2020) cumulative-probability score, WITHOUT the
randomized tie-breaking term from the original paper:

    s(x, y) = sum_{j : p_j(x) >= p_y(x)} p_j(x)

i.e. the total probability mass assigned to every item at least as
likely as the true item y. This is a standard, slightly conservative
(non-randomized) variant: it can only over-cover relative to the
randomized version. Calibration and coverage-checking are fully
vectorized and need no explicit sort; only the optional average
prediction-set-size metric needs one (see predicted_set_sizes()).

Modeling caveat: the base SASRec model's item vocabulary is built from
train_df only. Any item that never appeared in train_df --
which, by construction, includes every item_coldness == 0 ("zero_shot")
item in calib/test -- shares a single UNKNOWN_ITEM embedding with every
other such item. The model therefore cannot distinguish between
DIFFERENT unseen items at all: they all get the exact same predicted
probability p_UNK, and so the exact same nonconformity score. Coverage
on the item zero_shot bucket is consequently an all-or-nothing
property of that one shared score, not an average over per-item
behavior: the ID-based model has no signal to tell new items apart.
"""

from __future__ import annotations

import numpy as np
import torch

from coldstart.model.sasrec import PAD_ID


def _masked_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Softmax over the catalog with PAD_ID excluded (never a valid
    recommendation). UNK_ID is deliberately left IN -- see module
    docstring."""
    logits = logits.clone()
    logits[:, PAD_ID] = float("-inf")
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def batched_nonconformity_scores(
    model,
    hist_matrix: torch.Tensor,  # (N, maxlen) on CPU; moved to device in chunks
    target_idx: torch.Tensor,  # (N,) on CPU
    device: torch.device,
    batch_size: int = 512,
    score: str = "aps",
) -> np.ndarray:
    """
    Nonconformity score of every (history, target) pair, in batches,
    on `device`. Returns an (N,) float64 numpy array.

    score="aps" (default):
        s(x, y) = sum_{j: p_j >= p_y} p_j
    score="lac" (least ambiguous set-valued classifier, Sadinle et al.
    2019):
        s(x, y) = 1 - p_y
    LAC's set {y : 1 - p_y <= q} = {y : p_y >= 1 - q} is known to give
    the smallest average sets under marginal coverage; it is the
    robustness check that the cold-item undercoverage and its set-size
    price are not artifacts of the APS score.
    """
    if score not in ("aps", "lac"):
        raise ValueError(f"unknown score {score!r}")
    model.eval()
    n = hist_matrix.shape[0]
    scores = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        hist = hist_matrix[start:end].to(device)
        tgt = target_idx[start:end].to(device)

        logits = model.score_all_items(hist)  # (B, num_items)
        probs = _masked_softmax(logits)
        p_true = probs.gather(1, tgt.unsqueeze(1))  # (B, 1)
        if score == "aps":
            s = (probs * (probs >= p_true)).sum(dim=1)  # (B,)
            scores[start:end] = s.double().cpu().numpy()
        else:
            scores[start:end] = (1.0 - p_true.squeeze(1).double()).cpu().numpy()
    return scores


def calibrate_threshold(calib_scores: np.ndarray, alpha: float) -> float:
    """
    Standard finite-sample-corrected split-conformal quantile:
        q_hat = the ceil((n+1)(1-alpha))/n empirical quantile of
                calib_scores.
    This is what gives the FINITE-SAMPLE marginal coverage guarantee
    (>= 1 - alpha over calib_df's own distribution), not just an
    asymptotic one.
    """
    n = len(calib_scores)
    if n == 0:
        raise ValueError("calib_scores is empty")
    # Exact split-conformal quantile: the k-th smallest calibration score,
    # k = ceil((n+1)(1-alpha)), and +inf when k > n (too few examples to
    # certify 1-alpha).
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    if k < 1:
        return float("-inf")
    return float(np.partition(np.asarray(calib_scores, dtype=np.float64), k - 1)[k - 1])


def coverage(test_scores: np.ndarray, q_hat: float) -> np.ndarray:
    """Boolean array: True where the true item's score clears the
    calibrated threshold, i.e. the true item is inside the prediction
    set at this threshold."""
    return test_scores <= q_hat


@torch.no_grad()
def predicted_set_sizes(
    model,
    hist_matrix: torch.Tensor,
    q_hat,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """
    Prediction SET SIZE (number of items included) for each row in
    hist_matrix -- needs an explicit sort per row, so this is the more
    expensive metric. Callers should pass an already-subsampled
    hist_matrix if running this on the full test set would be too slow
    (see scripts/conformal_eval.py's --set-size-sample, which handles
    the subsampling so the SAME indices can be reused to align bucket
    labels for reporting).

    q_hat: either a single float (standard, non-Mondrian conformal --
    one threshold for every row) or a 1-D array-like of length
    hist_matrix.shape[0] giving each row its OWN threshold (Mondrian).
    Callers subsampling hist_matrix must
    subsample q_hat with the exact same indices, in the same order.
    """
    model.eval()
    n = hist_matrix.shape[0]
    sizes = np.empty(n, dtype=np.int64)
    q_hat_arr = None
    if not isinstance(q_hat, (int, float)):
        q_hat_arr = np.asarray(q_hat, dtype=np.float64)
        if len(q_hat_arr) != n:
            raise ValueError(
                f"q_hat array length ({len(q_hat_arr)}) must match "
                f"hist_matrix's row count ({n})"
            )
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        hist = hist_matrix[start:end].to(device)
        logits = model.score_all_items(hist)
        probs = _masked_softmax(logits)
        sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        # Guard fp-summation rounding so the last column is always >= 1.0
        # (probabilities sum to ~1.0 but float32 cumsum can land a hair
        # under it), which guarantees `reached` below always has a True.
        cum[:, -1] = torch.clamp(cum[:, -1], min=1.0)
        if q_hat_arr is None:
            reached = cum >= q_hat
        else:
            threshold = torch.as_tensor(
                q_hat_arr[start:end], dtype=cum.dtype, device=cum.device
            ).unsqueeze(1)
            reached = cum >= threshold
        # `reached` is monotonic (False...False, True...True) along the
        # sorted dimension, since cum is non-decreasing. The count of
        # False entries therefore EQUALS the (0-indexed) position of the
        # first True -- this avoids relying on torch.argmax's tie-
        # breaking behavior under ties, which isn't guaranteed stable
        # across devices.
        first_true_pos = (~reached).sum(dim=-1)
        k = first_true_pos + 1
        sizes[start:end] = k.cpu().numpy()
    return sizes
