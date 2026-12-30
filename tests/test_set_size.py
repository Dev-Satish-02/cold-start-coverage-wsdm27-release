"""
Brute-force correctness tests for coldstart.set_size. Run with:
    pytest -q tests/

Every function is checked against a slow, obviously-correct reference
implementation on small random inputs (including deliberate ties).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    bin_index_left_closed,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)


def _random_probs_with_ties(rng, b=6, v=40):
    raw = rng.integers(1, 6, size=(b, v)).astype(np.float64)  # small ints -> many exact ties
    raw[:, 0] = 0.0  # PAD
    return torch.tensor(raw / raw.sum(axis=1, keepdims=True))


def _bruteforce_scores(p: np.ndarray) -> np.ndarray:
    b, v = p.shape
    out = np.empty_like(p)
    for i in range(b):
        for j in range(v):
            out[i, j] = p[i][p[i] >= p[i, j]].sum()
    return out


def test_aps_scores_match_definition_with_ties():
    rng = np.random.default_rng(0)
    probs = _random_probs_with_ties(rng)
    s_sorted, order = aps_scores_all_candidates(probs)
    s = scores_in_item_order(s_sorted, order).numpy()
    np.testing.assert_allclose(s, _bruteforce_scores(probs.numpy()), atol=1e-12)


def test_set_sizes_with_per_candidate_thresholds():
    rng = np.random.default_rng(1)
    probs = _random_probs_with_ties(rng)
    s_ref = _bruteforce_scores(probs.numpy())
    thresholds = rng.uniform(0.2, 1.0, size=probs.shape)
    thresholds[:, 0] = -np.inf  # PAD never counted

    s_sorted, order = aps_scores_all_candidates(probs)
    got = set_sizes(s_sorted, order, torch.tensor(thresholds)).numpy()
    expected = (s_ref <= thresholds).sum(axis=1)
    np.testing.assert_array_equal(got, expected)


def test_scalar_threshold_is_a_prefix_of_the_ranking():
    # With one threshold for every candidate, the set must be exactly
    # the items with s <= q, which is a prefix of the ranked list.
    rng = np.random.default_rng(2)
    probs = _random_probs_with_ties(rng)
    q = 0.7
    thr = torch.full(probs.shape, q, dtype=torch.float64)
    thr[:, 0] = -np.inf
    s_sorted, order = aps_scores_all_candidates(probs)
    got = set_sizes(s_sorted, order, thr).numpy()
    expected = (_bruteforce_scores(probs.numpy()) <= q).sum(axis=1)
    np.testing.assert_array_equal(got, expected)


def test_coldness_snapshots_match_bruteforce():
    rng = np.random.default_rng(3)
    n_events, vocab = 2000, 30
    ts = np.sort(rng.integers(0, 500, n_events))  # many timestamp ties
    items = rng.integers(0, vocab, n_events)
    queries = rng.integers(0, 520, 300)

    got = np.empty((len(queries), vocab), dtype=np.int64)
    for positions, counts in coldness_snapshots(ts, items, queries, vocab, chunk_size=37):
        got[positions] = counts

    for qi, t in enumerate(queries):
        expected = np.bincount(items[ts < t], minlength=vocab)
        np.testing.assert_array_equal(got[qi], expected)


def test_bucket_index_matches_pd_cut_right_closed():
    rng = np.random.default_rng(4)
    values = rng.integers(1, 500, 5000).astype(np.float64)
    edges = np.array([0.0, 71.0, 272.0, np.inf])
    expected = pd.cut(values, bins=edges, labels=[0, 1, 2], right=True, include_lowest=True).astype(int)
    got = bucket_index_right_closed(torch.tensor(values), torch.tensor(edges[1:-1])).numpy()
    np.testing.assert_array_equal(got, np.asarray(expected))


def test_bin_index_matches_np_digitize():
    rng = np.random.default_rng(5)
    values = rng.integers(0, 1000, 5000).astype(np.float64)
    inner = np.array([10.0, 50.0, 50.0 + 1e-9, 200.0, 700.0])
    n_bins = len(inner) + 1
    expected = np.clip(np.digitize(values, inner), 0, n_bins - 1)
    got = bin_index_left_closed(torch.tensor(values), torch.tensor(inner), n_bins).numpy()
    np.testing.assert_array_equal(got, expected)


def test_batched_aps_exact_matches_definition_and_candidate_routine():
    from coldstart.set_size import batched_aps_exact

    class Stub:
        def __init__(self, logits):
            self.logits = logits

        def eval(self):
            return self

        def score_all_items(self, hist):
            return self.logits[hist[:, 0]]

    rng = np.random.default_rng(6)
    n, v = 20, 30
    # integer logits -> exact probability ties; rows 0-9 identical (a zero-shot-style atom)
    logits = torch.tensor(rng.integers(0, 4, size=(n, v)).astype(np.float32))
    logits[:10] = logits[0]
    hist = torch.zeros((n, 3), dtype=torch.long)
    hist[:, 0] = torch.arange(n)
    target = torch.tensor(rng.integers(1, v, n), dtype=torch.long)
    got = batched_aps_exact(Stub(logits), hist, target, torch.device("cpu"), batch_size=7)

    masked = logits.clone()
    masked[:, 0] = float("-inf")
    probs = torch.softmax(masked, dim=-1)
    ref = _bruteforce_scores(probs.double().numpy())
    np.testing.assert_allclose(got, ref[np.arange(n), target.numpy()], atol=1e-12)
    # bitwise identical to the candidate routine, which is what makes exact sets consistent
    s_sorted, order = aps_scores_all_candidates(probs)
    cand = scores_in_item_order(s_sorted, order).numpy()
    assert np.array_equal(got, cand[np.arange(n), target.numpy()])


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))