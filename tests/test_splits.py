"""
Correctness tests for coldstart.splits. Run with:
    pip install pytest
    pytest -q tests/

If the split/coldness logic leaked future information, every downstream
coverage number would be invalid.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.splits import (  # noqa: E402
    add_running_coldness,
    assign_coldness_buckets,
    temporal_split,
)


def _toy_df() -> pd.DataFrame:
    # user 1 interacts 3 times (t=1,3,5); user 2 interacts twice (t=2,4);
    # item 100 appears at t=1,2,4; item 200 appears once at t=3;
    # item 300 appears once at t=5 (a brand-new item at the very end).
    return pd.DataFrame(
        {
            "user_id": [1, 2, 1, 2, 1],
            "item_id": [100, 100, 200, 100, 300],
            "timestamp": [1, 2, 3, 4, 5],
        }
    )


def test_add_running_coldness_no_leakage():
    df = add_running_coldness(_toy_df())
    df = df.sort_values("timestamp").reset_index(drop=True)

    # user 1's interactions at t=1,3,5 -> coldness 0,1,2
    u1 = df[df["user_id"] == 1].sort_values("timestamp")
    assert u1["user_coldness"].tolist() == [0, 1, 2]

    # user 2's interactions at t=2,4 -> coldness 0,1
    u2 = df[df["user_id"] == 2].sort_values("timestamp")
    assert u2["user_coldness"].tolist() == [0, 1]

    # item 100's interactions at t=1,2,4 -> coldness 0,1,2
    i100 = df[df["item_id"] == 100].sort_values("timestamp")
    assert i100["item_coldness"].tolist() == [0, 1, 2]

    # item 300 appears once, at the end -> coldness 0 (true zero-shot item)
    i300 = df[df["item_id"] == 300]
    assert i300["item_coldness"].tolist() == [0]


def test_temporal_split_no_overlap_no_future_leak():
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame(
        {
            "user_id": rng.integers(0, 50, n),
            "item_id": rng.integers(0, 80, n),
            "timestamp": np.arange(n),  # strictly increasing, no ties
        }
    )
    train_df, calib_df, test_df = temporal_split(df, train_frac=0.6, calib_frac=0.2)

    assert len(train_df) + len(calib_df) + len(test_df) == n
    assert train_df["timestamp"].max() < calib_df["timestamp"].min()
    assert calib_df["timestamp"].max() < test_df["timestamp"].min()


def test_bucket_edges_come_from_calib_only():
    rng = np.random.default_rng(1)
    calib_df = pd.DataFrame({"user_coldness": rng.integers(1, 100, 300)})
    test_df = pd.DataFrame({"user_coldness": rng.integers(1, 100, 300)})

    _, _, edges_a = assign_coldness_buckets(
        calib_df, test_df, "user_coldness", n_buckets=3
    )

    # Perturbing test_df's distribution must not change the edges --
    # edges are a function of calib_df alone.
    test_df_perturbed = test_df.copy()
    test_df_perturbed["user_coldness"] = 9999
    _, _, edges_b = assign_coldness_buckets(
        calib_df, test_df_perturbed, "user_coldness", n_buckets=3
    )
    assert np.array_equal(edges_a, edges_b)


def test_zero_coldness_always_zero_shot_bucket():
    df = pd.DataFrame({"user_coldness": [0, 0, 5, 10, 50, 90]})
    calib_df, test_df, _ = assign_coldness_buckets(
        df, df.copy(), "user_coldness", n_buckets=3
    )
    zero_rows = calib_df[calib_df["user_coldness"] == 0]
    assert (zero_rows["user_coldness_bucket"] == "zero_shot").all()


def test_no_nan_when_test_exceeds_calib_max():
    # A test-set value larger than anything seen in
    # calib must NOT be silently dropped (NaN) -- it belongs in the
    # top bucket, since it's "at least as warm as" the warmest calib
    # threshold. pd.cut() returns NaN past its last bin edge, which would
    # silently drop rows from every per-bucket table.
    calib_df = pd.DataFrame({"user_coldness": [1, 5, 10, 20, 30, 40, 50, 60, 70, 80]})
    test_df = pd.DataFrame({"user_coldness": [1, 5, 999_999]})  # way beyond calib's max (80)

    calib_out, test_out, edges = assign_coldness_buckets(
        calib_df, test_df, "user_coldness", n_buckets=3
    )
    assert not test_out["user_coldness_bucket"].isna().any()
    assert len(test_out) == len(test_df)
    # the extreme value must land in the top bucket, not vanish
    assert np.isinf(edges[-1])
    extreme_bucket = test_out.loc[test_out["user_coldness"] == 999_999, "user_coldness_bucket"].iloc[0]
    assert pd.notna(extreme_bucket)
    assert extreme_bucket == "warm"  # the top of the default cold/medium/warm names


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))