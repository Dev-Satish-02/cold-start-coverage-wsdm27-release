"""
Correctness tests for coldstart.floor_check. Run with:
    pip install pytest
    pytest -q tests/

Two scenarios with a stub model (no real training):
  1. UNINFORMATIVE: the true item's score is drawn i.i.d. with every
     other bucket-b candidate's score, so its rank is truly uniform.
     The bound should hold near-tightly: observed set size should
     land close to (1-alpha)*N_b, and the KS test should NOT reject
     uniformity.
  2. INFORMATIVE: the true item is given a systematically higher score
     than other bucket-b candidates. The observed set size should be
     well BELOW the floor (a real model needs a much smaller set to
     cover an item it can actually identify), and the KS test SHOULD
     reject uniformity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import calibrate_threshold  # noqa: E402
from coldstart.floor_check import floor_check, rank_within_bucket, uniform_ks_test  # noqa: E402
from coldstart.set_size import aps_scores_all_candidates, scores_in_item_order  # noqa: E402


class _StubModel:
    """score_all_items returns precomputed logits, row i selected by hist[i, 0]."""

    def __init__(self, logits: torch.Tensor):
        self.logits = logits

    def eval(self):
        return self

    def score_all_items(self, hist: torch.Tensor) -> torch.Tensor:
        return self.logits[hist[:, 0]]


def _scenario(rng, informative: bool, n=4000, v=200, n_bucket=150):
    """v candidates total; first n_bucket are "bucket b" (cold), rest are not.
    True label is always index 0 (inside the bucket)."""
    logits = torch.tensor(rng.normal(0, 1, size=(n, v)), dtype=torch.float32)
    if informative:
        logits[:, 0] += 6.0  # true item systematically much more likely
    hist = torch.zeros((n, 3), dtype=torch.long)
    hist[:, 0] = torch.arange(n)
    target = torch.zeros(n, dtype=torch.long)  # true item is always candidate 0
    bucket_mask = torch.zeros((n, v), dtype=torch.bool)
    bucket_mask[:, :n_bucket] = True
    return _StubModel(logits), hist, target, bucket_mask


def test_uninformative_model_matches_floor_bound():
    rng = np.random.default_rng(0)
    model, hist, target, bucket_mask = _scenario(rng, informative=False)
    alpha = 0.1
    device = torch.device("cpu")

    # calibrate on a held-out synthetic calibration batch under the SAME null
    calib_model, calib_hist, calib_target, calib_bucket = _scenario(rng, informative=False, n=8000)
    calib_probs = torch.softmax(calib_model.logits[calib_hist[:, 0]], dim=-1)
    s_sorted, order = aps_scores_all_candidates(calib_probs)
    s_item = scores_in_item_order(s_sorted, order)
    calib_scores = s_item.gather(1, calib_target.unsqueeze(1)).squeeze(1).numpy()
    q_hat = calibrate_threshold(calib_scores, alpha)

    result = floor_check(model, hist, target, bucket_mask, q_hat, alpha, device, batch_size=256)

    # under a genuinely uninformative model, observed set size should be
    # close to the theoretical floor (within ~10% relative, allowing for
    # finite-sample calibration noise)
    rel_err = abs(result.observed_bucket_set_size - result.floor_size) / result.floor_size
    assert rel_err < 0.12
    # the rank distribution should NOT be flagged as significantly non-uniform
    assert result.ks_statistic < 0.06


def test_informative_model_beats_floor_bound():
    rng = np.random.default_rng(1)
    model, hist, target, bucket_mask = _scenario(rng, informative=True)
    alpha = 0.1
    device = torch.device("cpu")

    calib_model, calib_hist, calib_target, calib_bucket = _scenario(rng, informative=True, n=8000)
    calib_probs = torch.softmax(calib_model.logits[calib_hist[:, 0]], dim=-1)
    s_sorted, order = aps_scores_all_candidates(calib_probs)
    s_item = scores_in_item_order(s_sorted, order)
    calib_scores = s_item.gather(1, calib_target.unsqueeze(1)).squeeze(1).numpy()
    q_hat = calibrate_threshold(calib_scores, alpha)

    result = floor_check(model, hist, target, bucket_mask, q_hat, alpha, device, batch_size=256)

    # a genuinely informative model needs a MUCH smaller set than the floor
    assert result.observed_bucket_set_size < 0.3 * result.floor_size
    # and the rank distribution should be clearly detected as non-uniform
    assert result.ks_statistic > 0.3


def test_rank_within_bucket_matches_definition():
    rng = np.random.default_rng(2)
    b, v = 10, 30
    probs = torch.tensor(rng.uniform(0, 1, size=(b, v)))
    true_idx = torch.tensor(rng.integers(0, v, b))
    bucket_mask = torch.tensor(rng.random((b, v)) < 0.5)
    bucket_mask[torch.arange(b), true_idx] = True  # true item always in its own bucket

    got = rank_within_bucket(probs, true_idx, bucket_mask).numpy()
    for i in range(b):
        true_p = probs[i, true_idx[i]]
        expected = int(((probs[i] > true_p) & bucket_mask[i]).sum())
        assert got[i] == expected


def test_uniform_ks_low_for_uniform_ranks():
    rng = np.random.default_rng(3)
    n_bucket = np.full(5000, 100.0)
    ranks = rng.integers(0, 100, 5000).astype(np.float64)
    stat, _ = uniform_ks_test(ranks, n_bucket)
    assert stat < 0.03


def test_uniform_ks_high_for_concentrated_ranks():
    n_bucket = np.full(5000, 100.0)
    ranks = np.zeros(5000)  # always rank 0 -- maximally non-uniform
    stat, _ = uniform_ks_test(ranks, n_bucket)
    assert stat > 0.9


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))