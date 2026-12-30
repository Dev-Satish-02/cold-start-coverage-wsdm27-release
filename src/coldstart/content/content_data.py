"""
Training data and availability-aware scoring for the content-aware
model.

TRAINING: examples are built from training-window sequences exactly as
for the ID model (coldstart.model.dataset.SASRecTrainDataset), with two
differences. There is no UNK injection -- every item has its own vector.
And negatives are sampled only from training-window items, since
sampling a later item as a negative would reveal that it exists before
it appears.

SCORING: at an instance with timestamp t, the candidates are exactly the
items available then (catalog.first_ts <= t). Unavailable items and PAD
get logit -inf, so they carry zero probability, never enter a prediction
set, and never count toward set size or rank. APS scores use the same
exact float64 tie-aware routine as the ID model
(coldstart.set_size.aps_scores_all_candidates), so both models are scored
identically.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from coldstart.model.dataset import pad_left
from coldstart.model.sasrec import PAD_ID
from coldstart.set_size import aps_scores_all_candidates, scores_in_item_order


class ContentTrainDataset(Dataset):
    def __init__(self, sequences: dict, neg_pool: np.ndarray, maxlen: int = 50, seed: int = 0,
                 exclude_last: bool = False):
        if len(neg_pool) < 2:
            raise ValueError("need at least 2 training items to sample negatives")
        rng = np.random.default_rng(seed)
        self.examples = []
        for seq in sequences.values():
            if len(seq) < 2:
                continue
            end = len(seq) - 1 if exclude_last else len(seq)
            for t in range(1, end):
                pos = seq[t]
                neg = int(neg_pool[rng.integers(len(neg_pool))])
                while neg == pos:
                    neg = int(neg_pool[rng.integers(len(neg_pool))])
                self.examples.append((pad_left(seq[max(0, t - maxlen):t], maxlen), pos, neg))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i):
        hist, pos, neg = self.examples[i]
        return torch.tensor(hist, dtype=torch.long), torch.tensor(pos), torch.tensor(neg)


def availability_mask(row_ts: torch.Tensor, first_ts: torch.Tensor) -> torch.Tensor:
    """(B, N) bool: item j is available at row i iff first_ts[j] <= row_ts[i]; PAD never."""
    avail = first_ts.unsqueeze(0) <= row_ts.unsqueeze(1)
    avail[:, PAD_ID] = False
    return avail


def masked_probs(logits: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits.masked_fill(~avail, float("-inf")), dim=-1)


@torch.no_grad()
def batched_available_stats(model, hist_matrix: torch.Tensor, target_idx: torch.Tensor, row_ts: np.ndarray,
                            first_ts: np.ndarray, device: torch.device, batch_size: int = 256):
    """
    One pass over (history, true item, timestamp). Returns (N,) arrays:
      aps     exact APS score of the true item among available items
      r       rank of the true item in a fixed list of available items (#{p > p_true} + 1)
      n_avail number of available candidates at that instance
    Raises if a true item is unavailable at its own timestamp (a leakage bug).
    """
    model.eval()
    first_ts_t = torch.as_tensor(first_ts, dtype=torch.float64, device=device)
    n = hist_matrix.shape[0]
    aps = np.empty(n, dtype=np.float64)
    r = np.empty(n, dtype=np.int64)
    n_avail = np.empty(n, dtype=np.int64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        ts = torch.as_tensor(row_ts[start:end], dtype=torch.float64, device=device)
        avail = availability_mask(ts, first_ts_t)
        tgt = target_idx[start:end].to(device).unsqueeze(1)
        if not bool(avail.gather(1, tgt).all()):
            raise AssertionError("a true item is not available at its own timestamp")
        probs = masked_probs(model.score_all_items(hist_matrix[start:end].to(device)), avail)
        s_sorted, order = aps_scores_all_candidates(probs)
        aps[start:end] = scores_in_item_order(s_sorted, order).gather(1, tgt).squeeze(1).cpu().numpy()
        p_true = probs.gather(1, tgt)
        r[start:end] = ((probs > p_true).sum(1) + 1).cpu().numpy()
        n_avail[start:end] = avail.sum(1).cpu().numpy()
    return aps, r, n_avail
