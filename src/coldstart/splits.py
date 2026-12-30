"""
Leakage-safe temporal splitting and coldness computation.

Core invariant enforced throughout this module: for any interaction at
time t, its "coldness" (user or item) is computed using ONLY interactions
that occurred strictly before t. A bucket therefore
uses only information that was available at prediction time.

Two requirements, both handled here:
  1. Coldness must come from true global history (not just the train
     partition) -- call add_running_coldness() on the FULL dataframe
     BEFORE calling temporal_split().
  2. Bucket edges must come from the calibration set only, never from
     the test set -- assign_coldness_buckets() takes calib_df and
     test_df separately and only ever looks at calib_df to pick edges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"user_id", "item_id", "timestamp"}


def _check_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def add_running_coldness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds two columns:
      - user_coldness: # of this user's PRIOR interactions (strictly
        before this row's timestamp)
      - item_coldness: # of this item's PRIOR exposures (strictly
        before this row's timestamp)

    Ties in timestamp (same user/item, identical timestamp, different
    row) are broken by original row order via a stable sort. This can
    only ever make a point look slightly colder than it truly is
    (undercounts same-timestamp priors), never the reverse -- so it
    never leaks future information, only occasionally under-credits
    simultaneous history.
    """
    _check_columns(df)
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # cumcount() within each group, on data already sorted by time, gives
    # exactly "# of this entity's interactions strictly before this row".
    df["user_coldness"] = df.groupby("user_id").cumcount()
    df["item_coldness"] = df.groupby("item_id").cumcount()
    return df


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    calib_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits by GLOBAL timestamp quantiles -- never by shuffling and never
    by a per-user fraction (both leak future interactions into
    training/calibration for some users while starving others).

    Returns (train_df, calib_df, test_df). Run add_running_coldness()
    on the full df BEFORE this, so coldness reflects true history across
    the whole timeline rather than just the partition it ends up in.
    """
    _check_columns(df)
    if not 0 < train_frac < 1 or not 0 < calib_frac < 1:
        raise ValueError("train_frac and calib_frac must be in (0, 1)")
    if train_frac + calib_frac >= 1:
        raise ValueError("train_frac + calib_frac must leave room for a test split")

    ts_sorted = np.sort(df["timestamp"].to_numpy())
    n = len(ts_sorted)
    t1 = ts_sorted[int(n * train_frac)]
    t2 = ts_sorted[int(n * (train_frac + calib_frac))]

    train_df = df[df["timestamp"] < t1].copy()
    calib_df = df[(df["timestamp"] >= t1) & (df["timestamp"] < t2)].copy()
    test_df = df[df["timestamp"] >= t2].copy()
    return train_df, calib_df, test_df


def assign_coldness_buckets(
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    coldness_col: str,
    n_buckets: int = 3,
    bucket_names: list[str] | None = None,
    bucket_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Defines bucket edges from the CALIBRATION set's coldness distribution
    only, then applies those same edges to both calib_df and test_df.

    A "zero_shot" bucket is carved out first for coldness == 0 (no prior
    interactions at all). The remaining n_buckets are quantile bins of the
    calib set's non-zero coldness values (default: cold / medium / warm
    terciles).

    bucket_col defaults to f"{coldness_col}_bucket" -- pass it explicitly
    when calling this twice (once for user_coldness, once for
    item_coldness) so the two calls don't overwrite the same column.

    Returns (calib_df_with_bucket, test_df_with_bucket, edges).
    """
    if bucket_names is None:
        bucket_names = ["cold", "medium", "warm"][:n_buckets]
    if len(bucket_names) != n_buckets:
        raise ValueError("bucket_names must have length n_buckets")
    if bucket_col is None:
        bucket_col = f"{coldness_col}_bucket"

    calib_df = calib_df.copy()
    test_df = test_df.copy()

    nonzero_calib = calib_df.loc[calib_df[coldness_col] > 0, coldness_col]
    if len(nonzero_calib) < n_buckets:
        raise ValueError(
            "Not enough non-zero-coldness calibration points to form "
            f"{n_buckets} quantile buckets; found {len(nonzero_calib)}. "
            "Widen the calibration window or reduce n_buckets."
        )

    quantiles = np.linspace(0, 1, n_buckets + 1)
    edges = np.quantile(nonzero_calib, quantiles)
    edges[0] = 0  # leftmost bin starts exactly at the smallest nonzero value
    # Rightmost edge is left OPEN (extended to +inf): a test-set user/item
    # can legitimately have MORE prior interactions than the warmest
    # calib-period user/item did (calib is an earlier time window), and
    # pd.cut() silently returns NaN for any value past its last bin edge.
    # Without this, those test rows would vanish from every per-bucket
    # table without warning.
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) - 1 < n_buckets:
        raise ValueError(
            "Coldness distribution too degenerate to form distinct quantile "
            "buckets (too many repeated values). Reduce n_buckets or widen "
            "the calibration window."
        )
    used_names = bucket_names[: len(edges) - 1]

    def _bucket(df: pd.DataFrame) -> pd.Series:
        is_zero = df[coldness_col] == 0
        bucketed = pd.cut(
            df[coldness_col],
            bins=edges,
            labels=used_names,
            include_lowest=True,
            right=True,
        ).astype(object)
        bucketed[is_zero] = "zero_shot"
        return bucketed

    calib_df[bucket_col] = _bucket(calib_df)
    test_df[bucket_col] = _bucket(test_df)
    assert not calib_df[bucket_col].isna().any(), "unexpected NaN in calib bucket assignment"
    assert not test_df[bucket_col].isna().any(), "unexpected NaN in test bucket assignment"
    return calib_df, test_df, edges