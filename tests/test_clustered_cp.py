"""
Correctness tests for coldstart.clustered_cp. Run with:
    pip install pytest
    pytest -q tests/

Core test: a synthetic scenario with two genuinely different item
"hardness" groups that do NOT correspond to any coldness bucket (items
of both hardness levels are equally cold) -- something coldness-based
Mondrian could not separate but item-profile clustering should. Verify
clustered CP achieves close to nominal coverage within each TRUE
hardness group once clustered, even though a single pooled threshold
would not.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.clustered_cp import (  # noqa: E402
    RARE_CLUSTER,
    assign_item_clusters,
    calibrate_threshold,
    cluster_of_items,
    clustered_calibrate,
    clustered_thresholds_for_rows,
    compute_item_profiles,
)
from coldstart.conformal import coverage  # noqa: E402


def test_compute_item_profiles_matches_manual_mean():
    scores = np.array([0.1, 0.3, 0.5, 0.9, 0.2])
    items = np.array([10, 10, 20, 20, 30])
    profiles = compute_item_profiles(scores, items)
    assert abs(profiles[10] - 0.2) < 1e-12
    assert abs(profiles[20] - 0.7) < 1e-12
    assert abs(profiles[30] - 0.2) < 1e-12


def test_assign_item_clusters_balanced_and_ordered():
    rng = np.random.default_rng(0)
    profiles = {i: float(v) for i, v in enumerate(rng.uniform(0, 1, 10_000))}
    cluster_map = assign_item_clusters(profiles, n_clusters=10)
    assert set(cluster_map.values()) == set(range(10))
    counts = np.bincount(list(cluster_map.values()))
    assert np.all(np.abs(counts - 1000) < 50)  # roughly balanced
    # ordering: items with lower profile values must get lower (or equal) cluster ids
    items_sorted = sorted(profiles, key=lambda i: profiles[i])
    clusters_in_order = [cluster_map[i] for i in items_sorted]
    assert clusters_in_order == sorted(clusters_in_order)


def test_cluster_of_items_routes_unmapped_to_rare():
    cluster_map = {1: 0, 2: 0, 3: 1}
    got = cluster_of_items(np.array([1, 2, 3, 99, 100]), cluster_map)
    np.testing.assert_array_equal(got, [0, 0, 1, RARE_CLUSTER, RARE_CLUSTER])


def test_pooled_threshold_undercovers_the_hard_group_by_profile():
    # Sanity check on the scenario itself, mirroring test_mondrian.py's
    # structure: a SINGLE pooled threshold should look fine marginally
    # but undercover the objectively harder item group.
    rng = np.random.default_rng(1)
    n_items, n_per_item = 200, 100
    hard_items = set(range(0, 50))  # first 50 items are "hard": high nonconformity scores
    item_idx = np.repeat(np.arange(n_items), n_per_item)
    scores = np.where(
        np.isin(item_idx, list(hard_items)),
        rng.beta(8, 2, len(item_idx)),  # hard: concentrated high (poorly covered by a lenient threshold)
        rng.beta(2, 8, len(item_idx)),  # easy: concentrated low
    )
    alpha = 0.1
    q_pooled = calibrate_threshold(scores, alpha)
    covered = coverage(scores, q_pooled)
    hard_mask = np.isin(item_idx, list(hard_items))
    assert covered[hard_mask].mean() < 0.8  # hard group undercovered by the pooled threshold


def test_clustered_cp_achieves_valid_coverage_per_true_group():
    rng = np.random.default_rng(2)
    n_items, n_per_item = 200, 150
    # exactly HALF the items are "hard" -- matches n_clusters=2's equal-
    # size quantile split. A 50/150 split with n_clusters=2 would force
    # 100 items into the "hard" cluster regardless of the true boundary,
    # diluting it with genuinely-easy items just to fill the quota --
    # that's a scenario/cluster-count mismatch, not a defect in
    # assign_item_clusters, which is documented as equal-size binning.
    hard_items = set(range(0, 100))
    item_idx = np.repeat(np.arange(n_items), n_per_item)
    scores = np.where(
        np.isin(item_idx, list(hard_items)),
        rng.beta(8, 2, len(item_idx)),
        rng.beta(2, 8, len(item_idx)),
    )
    # split into a "clustering" half (profiles) and a "calibration" half
    # (thresholds) -- SHUFFLE first, since real data interleaves items
    # naturally across time; without shuffling, a naive row-order split
    # here would give fit/cal completely disjoint item sets (an artifact
    # of this synthetic layout, not of the real time-ordered pipeline).
    perm = rng.permutation(len(scores))
    scores, item_idx = scores[perm], item_idx[perm]
    half = len(scores) // 2
    fit_scores, fit_items = scores[:half], item_idx[:half]
    cal_scores, cal_items = scores[half:], item_idx[half:]

    alpha = 0.1
    profiles = compute_item_profiles(fit_scores, fit_items)
    cluster_map = assign_item_clusters(profiles, n_clusters=2)  # should separate hard vs easy
    q_by_cluster = clustered_calibrate(cal_scores, cal_items, cluster_map, alpha)

    # evaluate on a FRESH test draw
    test_item_idx = np.repeat(np.arange(n_items), 200)
    test_scores = np.where(
        np.isin(test_item_idx, list(hard_items)),
        rng.beta(8, 2, len(test_item_idx)),
        rng.beta(2, 8, len(test_item_idx)),
    )
    thresholds = clustered_thresholds_for_rows(test_item_idx, cluster_map, q_by_cluster)
    covered = coverage(test_scores, thresholds)

    hard_mask = np.isin(test_item_idx, list(hard_items))
    # clustering by profile should recover the true hard/easy split and
    # give each its own valid threshold, close to nominal in both groups
    assert abs(covered[hard_mask].mean() - 0.9) < 0.04
    assert abs(covered[~hard_mask].mean() - 0.9) < 0.04


def test_missing_cluster_threshold_raises():
    with pytest.raises(ValueError):
        clustered_thresholds_for_rows(np.array([1, 2]), {1: 0, 2: 5}, {0: {"q_hat": 0.5, "n_calib": 10}})


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))