"""
Builds fixed-size (history, target) evaluation instances for calib_df
and test_df in a single chronological pass over the FULL combined
dataset (train + calib + test), so each instance's history is the
user's true prior interactions up to that point in real time -- not
just their prior interactions within the same split partition. A user
who interacted during train, then again during calib, has their calib
prediction genuinely conditioned on their train-period history, and
likewise a test-period prediction is conditioned on everything before
it (train AND calib).

This reuses the same vocab-encoding rule as training: an item
outside the train-only vocabulary encodes to UNK_ID. See
coldstart.conformal's module docstring for what that implies for
coverage on the item zero_shot bucket.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from coldstart.model.dataset import ItemVocab, pad_left


@dataclass
class EvalInstances:
    hist_matrix: torch.Tensor  # (N, maxlen) long
    target_idx: torch.Tensor  # (N,) long -- vocab-encoded target (may be UNK_ID)
    target_item_id: np.ndarray  # (N,) raw item ids, for reference/debugging
    user_coldness_bucket: np.ndarray  # (N,) object/str
    item_coldness_bucket: np.ndarray  # (N,) object/str
    user_coldness: np.ndarray  # (N,) float -- raw running count, for weighted CP
    item_coldness: np.ndarray  # (N,) float -- raw running count, for weighted CP
    timestamp: np.ndarray  # (N,) int64 -- for recency-weighted CP
    user_id: np.ndarray  # (N,) raw user ids, for cluster-bootstrap intervals

    def __len__(self) -> int:
        return self.hist_matrix.shape[0]


def build_calib_and_test_instances(
    train_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    vocab: ItemVocab,
    maxlen: int = 50,
) -> tuple[EvalInstances, EvalInstances]:
    """
    Single chronological pass over train_df + calib_df + test_df
    (concatenated in that order -- each is already internally time-
    sorted by the split code, and train times < calib times < test times, so
    the concatenation itself is globally time-sorted; we still
    defensively re-sort by timestamp here for robustness).

    For every row belonging to calib_df or test_df, captures the
    user's encoded item history strictly before that row (left-padded/
    truncated to maxlen) BEFORE appending the row's own item to that
    user's running history -- this is what makes it leakage-safe, same
    invariant as splits.py.
    """
    combined = pd.concat(
        [
            train_df.assign(_split="train"),
            calib_df.assign(_split="calib"),
            test_df.assign(_split="test"),
        ],
        ignore_index=True,
    )
    combined = combined.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    running_hist: dict = {}
    captured: dict = {"calib": [], "test": []}

    user_ids = combined["user_id"].to_numpy()
    item_ids = combined["item_id"].to_numpy()
    timestamps = combined["timestamp"].to_numpy()
    splits = combined["_split"].to_numpy()
    has_buckets = "user_coldness_bucket" in combined.columns
    ucb = combined["user_coldness_bucket"].to_numpy() if has_buckets else None
    icb = combined["item_coldness_bucket"].to_numpy() if has_buckets else None
    has_raw_coldness = "user_coldness" in combined.columns
    ucn = combined["user_coldness"].to_numpy() if has_raw_coldness else None
    icn = combined["item_coldness"].to_numpy() if has_raw_coldness else None

    for i in range(len(combined)):
        uid = user_ids[i]
        split = splits[i]
        if split in ("calib", "test"):
            hist = running_hist.get(uid, [])
            captured[split].append(
                {
                    "hist": pad_left(hist, maxlen),
                    "target_idx": vocab.encode(item_ids[i]),
                    "target_item_id": item_ids[i],
                    "user_coldness_bucket": ucb[i] if has_buckets else None,
                    "item_coldness_bucket": icb[i] if has_buckets else None,
                    "user_coldness": ucn[i] if has_raw_coldness else None,
                    "item_coldness": icn[i] if has_raw_coldness else None,
                    "timestamp": timestamps[i],
                    "user_id": uid,
                }
            )
        running_hist.setdefault(uid, []).append(vocab.encode(item_ids[i]))

    def _to_instances(rows: list) -> EvalInstances:
        hist_matrix = torch.tensor([r["hist"] for r in rows], dtype=torch.long)
        target_idx = torch.tensor([r["target_idx"] for r in rows], dtype=torch.long)
        target_item_id = np.array([r["target_item_id"] for r in rows])
        ucb_arr = np.array([r["user_coldness_bucket"] for r in rows], dtype=object)
        icb_arr = np.array([r["item_coldness_bucket"] for r in rows], dtype=object)
        ucn_arr = np.array([r["user_coldness"] for r in rows], dtype=np.float64)
        icn_arr = np.array([r["item_coldness"] for r in rows], dtype=np.float64)
        ts_arr = np.array([r["timestamp"] for r in rows], dtype=np.int64)
        uid_arr = np.array([r["user_id"] for r in rows])
        return EvalInstances(
            hist_matrix, target_idx, target_item_id, ucb_arr, icb_arr, ucn_arr, icn_arr, ts_arr, uid_arr
        )

    return _to_instances(captured["calib"]), _to_instances(captured["test"])