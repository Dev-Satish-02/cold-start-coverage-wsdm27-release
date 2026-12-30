"""
Tests for the score option of coldstart.conformal.batched_nonconformity_scores:
APS (default) and LAC (1 - p_y), checked against their
definitions with a stub model returning fixed logits.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.conformal import batched_nonconformity_scores  # noqa: E402


class _StubModel:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits

    def eval(self):
        return self

    def score_all_items(self, hist: torch.Tensor) -> torch.Tensor:
        return self.logits[hist[:, 0]]  # row index smuggled in via the first history slot


def _setup(rng, n=12, v=15):
    logits = torch.tensor(rng.normal(0, 2, size=(n, v)), dtype=torch.float32)
    hist = torch.zeros((n, 5), dtype=torch.long)
    hist[:, 0] = torch.arange(n)
    target = torch.tensor(rng.integers(1, v, n), dtype=torch.long)  # never PAD
    probs = logits.clone()
    probs[:, 0] = float("-inf")
    probs = torch.softmax(probs, dim=-1).numpy()
    return _StubModel(logits), hist, target, probs


def test_aps_default_matches_definition():
    rng = np.random.default_rng(0)
    model, hist, target, probs = _setup(rng)
    got = batched_nonconformity_scores(model, hist, target, torch.device("cpu"), batch_size=5)
    for i, y in enumerate(target.numpy()):
        assert abs(got[i] - probs[i][probs[i] >= probs[i, y]].sum()) < 1e-5


def test_lac_matches_definition():
    rng = np.random.default_rng(1)
    model, hist, target, probs = _setup(rng)
    got = batched_nonconformity_scores(model, hist, target, torch.device("cpu"), batch_size=5, score="lac")
    expected = 1.0 - probs[np.arange(len(target)), target.numpy()]
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_unknown_score_rejected():
    rng = np.random.default_rng(2)
    model, hist, target, _ = _setup(rng)
    with pytest.raises(ValueError):
        batched_nonconformity_scores(model, hist, target, torch.device("cpu"), score="raps")


def test_calibrate_threshold_is_exact_kth_order_statistic():
    from coldstart.conformal import calibrate_threshold

    rng = np.random.default_rng(10)
    for n in (5, 9, 10, 57, 1000):
        scores = rng.permutation(np.arange(1, n + 1, dtype=float))
        for alpha in (0.05, 0.1, 0.2, 0.3, 0.5):
            k = int(np.ceil((n + 1) * (1 - alpha)))
            expected = float("inf") if k > n else float(k)  # k-th smallest of 1..n is k
            assert calibrate_threshold(scores, alpha) == expected


def test_calibrate_threshold_finite_sample_coverage_holds():
    # The defining property: for exchangeable scores, P(test <= q) >= 1 - alpha.
    from coldstart.conformal import calibrate_threshold

    rng = np.random.default_rng(11)
    n, alpha, hits, trials = 50, 0.1, 0, 20000
    for _ in range(trials):
        draw = rng.normal(size=n + 1)
        hits += draw[-1] <= calibrate_threshold(draw[:-1], alpha)
    assert hits / trials >= 1 - alpha - 0.005  # guarantee (with Monte Carlo slack)
    assert hits / trials <= 1 - alpha + 1 / (n + 1) + 0.005  # and it is not needlessly conservative
