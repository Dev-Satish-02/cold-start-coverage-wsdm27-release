"""
Clustered conformal prediction, adapted from Ding, Angelopoulos,
Bates, Jordan & Tibshirani, "Class-Conditional Conformal Prediction
with Many Classes" (NeurIPS 2023).

Difference from M2/M5/M6: Mondrian-by-item-bucket
groups items by an EXTERNAL, domain-specific covariate -- coldness
(interaction count). Ding et al.'s clustering instead groups items by
the MODEL'S OWN behavior: items the model scores similarly (in
particular, similarly rarely/confidently as their own true label) are
pooled together, regardless of how many interactions they happen to
have. Most of our catalog's items have very few calibration
appearances (Ding et al.'s "many classes" setting is exactly this),
so items are grouped by a scalar profile -- each item's mean
nonconformity score across its own calibration appearances -- via
quantile binning (the 1-D reduction of their general clustering step).
Items with NO calibration appearance at all (no profile to cluster on)
fall into one shared "rare" cluster, mirroring how M1-M6 already treat
UNK-target rows as a separate, unstratified population.

This is a simplified adaptation. Ding et al.'s full method includes a
data-driven cluster-count selection rule and treats borderline-rare classes
separately. Here the cluster count is a hyperparameter and clusters are
quantile bins.

assign_item_clusters uses equal-size bins, so when the hard items are much
fewer than a bin's quota, that bin also holds easier items and its
threshold is less accurate. scripts/clustered_cp_eval.py therefore selects
n_clusters on the validation slice, as for the tau/omega of M4-M6.

As in M6's window selection, item profiles
and calibration use disjoint calibration portions (profiles from the
first 80% of the calibration window, thresholds from the last 20%,
i.e. the same fit/val split already used for tau/omega selection) so
clustering and calibration are not fit on the same data.
"""

from __future__ import annotations

import numpy as np

from coldstart.conformal import calibrate_threshold

RARE_CLUSTER = -1  # cluster id for items with no profile (no calibration appearance)


def compute_item_profiles(scores: np.ndarray, target_item_idx: np.ndarray) -> dict:
    """
    Mean nonconformity score per item, over the rows where that item is
    the true target. Returns {item_idx: mean_score}. Items that never
    appear as a target in `target_item_idx` are simply absent from the
    returned dict -- callers route them to RARE_CLUSTER.
    """
    order = np.argsort(target_item_idx, kind="mergesort")
    sorted_items = target_item_idx[order]
    sorted_scores = scores[order]
    unique_items, start_idx = np.unique(sorted_items, return_index=True)
    sums = np.add.reduceat(sorted_scores, start_idx)
    counts = np.diff(np.append(start_idx, len(sorted_items)))
    means = sums / counts
    return dict(zip(unique_items.tolist(), means.tolist()))


def assign_item_clusters(item_profiles: dict, n_clusters: int) -> dict:
    """
    Quantile-bins items by their profile value into n_clusters
    (roughly) equal-sized groups -- the 1-D case of k-means-style
    clustering, and a standard, transparent reduction for a scalar
    feature. Returns {item_idx: cluster_id in 0..n_clusters-1} for
    every item that had a profile; items without one are handled by
    the caller (RARE_CLUSTER), not by this function.
    """
    if not item_profiles:
        return {}
    items = np.array(list(item_profiles.keys()))
    values = np.array(list(item_profiles.values()))
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[order] = np.arange(len(values))
    cluster_ids = np.minimum((ranks * n_clusters) // len(values), n_clusters - 1)
    return dict(zip(items.tolist(), cluster_ids.tolist()))


def cluster_of_items(item_idx: np.ndarray, cluster_map: dict) -> np.ndarray:
    """Vectorized lookup with RARE_CLUSTER fallback for unmapped items."""
    return np.array([cluster_map.get(int(i), RARE_CLUSTER) for i in item_idx], dtype=np.int64)


def clustered_calibrate(calib_scores: np.ndarray, calib_item_idx: np.ndarray, cluster_map: dict, alpha: float) -> dict:
    """
    One threshold per cluster (including RARE_CLUSTER, calibrated on
    whatever calib rows map to it), via the standard finite-sample
    split-conformal quantile within each cluster's own scores.

    Returns {cluster_id: {"q_hat": float, "n_calib": int}}.
    """
    clusters = cluster_of_items(calib_item_idx, cluster_map)
    result = {}
    for c in np.unique(clusters):
        mask = clusters == c
        result[int(c)] = {"q_hat": calibrate_threshold(calib_scores[mask], alpha), "n_calib": int(mask.sum())}
    return result


def clustered_thresholds_for_rows(item_idx: np.ndarray, cluster_map: dict, q_hat_by_cluster: dict) -> np.ndarray:
    """Maps each row's true item to its cluster's threshold. Raises if a
    cluster present in item_idx has no calibrated threshold (should not
    happen if clustered_calibrate was run on data covering every
    cluster that can occur, including RARE_CLUSTER)."""
    clusters = cluster_of_items(item_idx, cluster_map)
    out = np.empty(len(clusters), dtype=np.float64)
    missing = set()
    for i, c in enumerate(clusters):
        entry = q_hat_by_cluster.get(int(c))
        if entry is None:
            missing.add(int(c))
            out[i] = np.nan
        else:
            out[i] = entry["q_hat"]
    if missing:
        raise ValueError(f"no calibrated threshold for cluster(s) {missing}")
    return out