"""
Open-vocabulary item catalog for the content-aware model.

The ID-based SASRec's vocabulary holds only training-window items; every
later item collapses into one UNK token. The content-aware model instead
indexes EVERY item in the timeline (training, calibration and test
windows), because each item gets its own embedding from its text.

Two per-item facts prevent leakage:

  first_ts  -- timestamp of the item's first interaction anywhere in the
               timeline. An item is AVAILABLE (recommendable) at time t
               iff first_ts <= t, so no item is ever recommended before
               it exists. The inequality is inclusive so that a brand-new
               item can be the true label at its own first interaction --
               the zero-shot case this model exists to handle.
  in_train  -- whether the item appears in the training window. Only those
               items get a learned ID embedding and can be sampled as
               training negatives; for everything else the model knows
               only the text.

Index 0 is PAD (matching coldstart.model.sasrec.PAD_ID), with
first_ts = +inf so it is never available. The class exposes encode(), so
coldstart.model.eval_data.build_calib_and_test_instances accepts it in
place of the ID vocabulary unchanged -- and it never returns UNK.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from coldstart.model.sasrec import PAD_ID


@dataclass
class ItemCatalog:
    item_ids: np.ndarray  # (N,) object; item_ids[0] is None (PAD)
    item_to_idx: dict
    first_ts: np.ndarray  # (N,) float64; first_ts[0] = +inf
    in_train: np.ndarray  # (N,) bool; in_train[0] = False

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def encode(self, item_id) -> int:
        """Catalog index of an item. Every item in the timeline is indexed,
        so an unknown id means a bug upstream: raise rather than map to UNK."""
        return self.item_to_idx[item_id]

    @classmethod
    def build(cls, train_df: pd.DataFrame, calib_df: pd.DataFrame, test_df: pd.DataFrame) -> "ItemCatalog":
        full = pd.concat([train_df[["item_id", "timestamp"]], calib_df[["item_id", "timestamp"]],
                          test_df[["item_id", "timestamp"]]], ignore_index=True)
        first = full.groupby("item_id")["timestamp"].min()
        # deterministic order: by first appearance, ties broken by the id's string form
        order = sorted(first.index, key=lambda i: (first[i], str(i)))
        item_ids = np.empty(len(order) + 1, dtype=object)
        item_ids[0] = None
        item_ids[1:] = order
        item_to_idx = {item: k + 1 for k, item in enumerate(order)}
        first_ts = np.empty(len(order) + 1, dtype=np.float64)
        first_ts[0] = np.inf
        first_ts[1:] = first.loc[order].to_numpy(dtype=np.float64)
        in_train = np.zeros(len(order) + 1, dtype=bool)
        train_items = set(train_df["item_id"].unique().tolist())
        in_train[1:] = [item in train_items for item in order]
        assert item_to_idx.get(None) is None and PAD_ID == 0
        return cls(item_ids, item_to_idx, first_ts, in_train)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"catalog_idx": np.arange(self.n_items), "item_id": self.item_ids,
                             "first_ts": self.first_ts, "in_train": self.in_train})

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "ItemCatalog":
        df = df.sort_values("catalog_idx")
        if not np.array_equal(df["catalog_idx"].to_numpy(), np.arange(len(df))):
            raise ValueError("catalog_idx must be exactly 0..N-1")
        item_ids = df["item_id"].to_numpy(dtype=object)
        item_to_idx = {item: int(k) for k, item in enumerate(item_ids) if k != PAD_ID}
        return cls(item_ids, item_to_idx, df["first_ts"].to_numpy(dtype=np.float64),
                   df["in_train"].to_numpy(dtype=bool))
