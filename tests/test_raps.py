"""
Brute-force correctness tests for coldstart.raps. Run with:
    pytest -q tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.raps import (  # noqa: E402
    batched_score_and_rank_stats,
    raps_from_stats,
    raps_scores_all_candidates,
)
from coldstart.set_size import aps_scores_all_candidates, scores_in_item_order, set_sizes  # noqa: E402


def _probs_with_ties(rng, b=6, v=40):
    raw = rng.integers(1, 6, size=(b, v)).astype(np.float64)
    raw[:, 0] = 0.0
    return torch.tensor(raw / raw.sum(axis=1, keepdims=True))


def _bruteforce_raps(p: np.ndarray, lam: float, k_reg: int) -> np.ndarray:
    out = np.empty_like(p)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            ge = p[i] >= p[i, j]
            out[i, j] = p[i][ge].sum() + lam * max(0, ge.sum() - k_reg)
    return out


def test_raps_matches_definition_with_ties():
    rng = np.random.default_rng(0)
    probs = _probs_with_ties(rng)
    for lam, k_reg in ((0.0, 5), (0.01, 5), (0.2, 1), (1.0, 20)):
        s_sorted, order = raps_scores_all_candidates(probs, lam, k_reg)
        got = scores_in_item_order(s_sorted, order).numpy()
        np.testing.assert_allclose(got, _bruteforce_raps(probs.numpy(), lam, k_reg), atol=1e-12)


def test_raps_with_zero_lambda_is_exactly_aps():
    rng = np.random.default_rng(1)
    probs = _probs_with_ties(rng)
    a, oa = aps_scores_all_candidates(probs)
    b, ob = raps_scores_all_candidates(probs, 0.0, 3)
    assert torch.equal(a, b) and torch.equal(oa, ob)


def test_raps_sorted_scores_stay_monotone():
    rng = np.random.default_rng(2)
    probs = _probs_with_ties(rng, b=20, v=60)
    s_sorted, _ = raps_scores_all_candidates(probs, 0.05, 7)
    assert torch.all(s_sorted[:, 1:] >= s_sorted[:, :-1] - 1e-15)


def test_raps_set_sizes_match_bruteforce_and_shrink():
    rng = np.random.default_rng(3)
    probs = _probs_with_ties(rng, b=10, v=50)
    q = 0.8
    thr = torch.full(probs.shape, q, dtype=torch.float64)
    thr[:, 0] = float("-inf")
    s_aps, o_aps = aps_scores_all_candidates(probs)
    s_raps, o_raps = raps_scores_all_candidates(probs, 0.02, 5)
    got = set_sizes(s_raps, o_raps, thr).numpy()
    expected = (_bruteforce_raps(probs.numpy(), 0.02, 5)[:, 1:] <= q).sum(axis=1)  # PAD excluded
    np.testing.assert_array_equal(got, expected)
    assert np.all(got <= set_sizes(s_aps, o_aps, thr).numpy())  # the penalty can only remove items


class _Stub:
    def __init__(self, logits):
        self.logits = logits

    def eval(self):
        return self

    def score_all_items(self, hist):
        return self.logits[hist[:, 0]]


def test_stats_pass_and_closed_form_raps():
    rng = np.random.default_rng(4)
    n, v = 25, 30
    logits = torch.tensor(rng.integers(0, 4, size=(n, v)).astype(np.float32))
    hist = torch.zeros((n, 2), dtype=torch.long)
    hist[:, 0] = torch.arange(n)
    target = torch.tensor(rng.integers(1, v, n))

    def mask(lg):
        lg = lg.clone()
        lg[:, 0] = float("-inf")
        return torch.softmax(lg, dim=-1)

    aps, m, r = batched_score_and_rank_stats(_Stub(logits), hist, target, torch.device("cpu"), 7, mask)
    p = mask(logits).double().numpy()
    t = target.numpy()
    for i in range(n):
        pt = p[i, t[i]]
        assert m[i] == (p[i] >= pt).sum()
        assert r[i] == (p[i] > pt).sum() + 1
    lam, k_reg = 0.03, 4
    brute = _bruteforce_raps(p, lam, k_reg)[np.arange(n), t]
    np.testing.assert_allclose(raps_from_stats(aps, m, lam, k_reg), brute, atol=1e-6)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
