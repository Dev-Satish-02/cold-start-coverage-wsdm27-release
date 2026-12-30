"""
Correctness tests for coldstart.bucket_defs. Run with:
    pip install pytest
    pytest -q tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.bucket_defs import absolute_edges, labels_from_edges, quintile_edges  # noqa: E402


def test_quintile_edges_shape_and_bounds():
    rng = np.random.default_rng(0)
    calib = rng.integers(1, 1000, 5000).astype(np.float64)
    edges = quintile_edges(calib)
    assert len(edges) == 6
    assert edges[0] == 0
    assert np.isinf(edges[-1])
    assert np.all(np.diff(edges[:-1]) > 0)  # strictly increasing (excluding the inf tail)


def test_quintile_edges_split_roughly_evenly():
    rng = np.random.default_rng(1)
    calib = rng.integers(1, 1000, 20_000).astype(np.float64)
    edges = quintile_edges(calib)
    names = ["q1", "q2", "q3", "q4", "q5"]
    labels = labels_from_edges(calib, edges, names)
    counts = pd.Series(labels).value_counts()
    # each non-empty quintile should hold roughly 1/5 of the data
    for name in names:
        assert abs(counts.get(name, 0) / len(calib) - 0.2) < 0.03


def test_absolute_edges_default_thresholds():
    edges = absolute_edges()
    np.testing.assert_array_equal(edges, [0.0, 10.0, 100.0, np.inf])


def test_absolute_edges_same_thresholds_both_datasets():
    # absolute edges do not depend on the data: two very different
    # distributions get identical edges.
    small_scale = np.array([1.0, 2.0, 3.0])
    large_scale = np.array([1000.0, 5000.0, 9000.0])
    assert np.array_equal(absolute_edges(), absolute_edges())  # trivially, but documents the intent
    labels_small = labels_from_edges(small_scale, absolute_edges(), ["cold", "medium", "warm"])
    labels_large = labels_from_edges(large_scale, absolute_edges(), ["cold", "medium", "warm"])
    assert list(labels_small) == ["cold", "cold", "cold"]
    assert list(labels_large) == ["warm", "warm", "warm"]


def test_labels_from_edges_matches_pd_cut_right_closed():
    rng = np.random.default_rng(2)
    values = rng.integers(0, 500, 5000).astype(np.float64)
    edges = np.array([0.0, 10.0, 100.0, np.inf])
    names = ["cold", "medium", "warm"]

    got = labels_from_edges(values, edges, names)
    expected = pd.cut(values, bins=edges, labels=names, right=True, include_lowest=True).astype(object)
    expected = np.asarray(expected)
    expected[values == 0] = "zero_shot"
    assert list(got) == list(expected)


def test_zero_always_zero_shot():
    values = np.array([0.0, 0.0, 1.0, 50.0, 500.0])
    edges = absolute_edges()
    labels = labels_from_edges(values, edges, ["cold", "medium", "warm"])
    assert list(labels[:2]) == ["zero_shot", "zero_shot"]
    assert "zero_shot" not in labels[2:]


def test_mismatched_edges_and_names_raises():
    with pytest.raises(ValueError):
        labels_from_edges(np.array([1.0]), np.array([0.0, 1.0, np.inf]), ["a", "b", "c"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))