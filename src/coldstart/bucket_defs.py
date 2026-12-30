"""
Alternative coldness-bucket definitions for the sensitivity analysis. The main
results use terciles of each dataset's own calibration distribution, so
MovieLens' "cold" tercile reaches 2,316 prior interactions while Amazon's
reaches only 61.

Two alternative definitions, both applied identically to MovieLens and
Amazon:

  1. QUINTILES: same relative-quantile idea as the main results, but
     five bins instead of three.
  2. ABSOLUTE: fixed interaction-count thresholds, the SAME numbers for
     both catalogs, independent of either dataset's own distribution.
     Default edges: zero_shot (0), cold [1,10), medium
     [10,100), warm [100, inf).

If the M1-undercovers / M6-closes-the-gap pattern holds under BOTH
alternatives, it is not an artifact of the tercile boundaries.
"""

from __future__ import annotations

import numpy as np


def quintile_edges(calib_coldness: np.ndarray) -> np.ndarray:
    """Same construction as coldstart.splits.assign_coldness_buckets's
    tercile edges, generalized to 5 bins. Edges from the non-zero
    calibration-window distribution only; zero_shot is handled
    separately, as in the main results."""
    nz = calib_coldness[calib_coldness > 0]
    edges = np.quantile(nz, np.linspace(0, 1, 6))
    edges[0] = 0
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) != 6:
        raise ValueError(f"degenerate quintile edges (too many ties in the data): {edges}")
    return edges


def absolute_edges(thresholds: tuple = (10, 100)) -> np.ndarray:
    """Fixed thresholds, identical for every dataset. `thresholds` gives
    the K-1 internal cut points for K buckets (K=3 by default: cold,
    medium, warm). Default: cold=(0,10], medium=(10,100], warm=(100,inf) --
    zero itself is handled separately by labels_from_edges (forced to
    "zero_shot" regardless of these edges), so the first bucket's
    effective floor is coldness=1, not an edge value."""
    return np.array([0.0, *thresholds, np.inf], dtype=np.float64)


def labels_from_edges(coldness: np.ndarray, edges: np.ndarray, names: list) -> np.ndarray:
    """edges has len(names)+1 entries: [0, inner cut points..., inf],
    defining len(names) right-closed intervals over the edges (matching
    coldstart.splits.assign_coldness_buckets's convention). Row i gets
    names[k] where edges[k] < coldness[i] <= edges[k+1] for non-zero
    coldness, and "zero_shot" where coldness == 0."""
    if len(edges) != len(names) + 1:
        raise ValueError(f"expected {len(names) + 1} edges for {len(names)} names, got {len(edges)}")
    idx = np.searchsorted(edges[1:-1], coldness, side="left")
    labels = np.array(names, dtype=object)[idx]
    labels = labels.astype(object)
    labels[coldness == 0] = "zero_shot"
    return labels