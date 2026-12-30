"""
MovieLens-25M loading and normalization into the project's canonical
interaction schema: user_id, item_id, timestamp, rating.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_movielens_25m(ratings_csv: str | Path) -> pd.DataFrame:
    """
    ratings_csv: path to ml-25m/ratings.csv
      (download: https://files.grouplens.org/datasets/movielens/ml-25m.zip)
    """
    df = pd.read_csv(
        ratings_csv,
        usecols=["userId", "movieId", "rating", "timestamp"],
        dtype={"userId": "int64", "movieId": "int64", "rating": "float32"},
    )
    df = df.rename(columns={"userId": "user_id", "movieId": "item_id"})
    # MovieLens timestamps are Unix seconds -- keep that unit; the
    # Amazon loader converts to seconds too, so both datasets share a
    # unit throughout the split/coldness logic.
    df["timestamp"] = df["timestamp"].astype("int64")
    return df[["user_id", "item_id", "timestamp", "rating"]]
