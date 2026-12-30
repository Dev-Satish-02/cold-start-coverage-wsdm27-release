"""
Amazon Reviews 2023 (McAuley Lab) loading for a single product category,
normalized into the project's canonical interaction schema.

Loading needs datasets<4.0 (pinned in requirements.txt), because later
versions removed script-based loading. Alternatively, read the .parquet
files directly with
`pd.read_parquet(hf_hub_download(repo_id=..., filename=..., repo_type="dataset"))`
instead of `load_dataset(...)`; the schema is the same.

Schema as listed in the dataset README: fields are rating, title, text, images, asin,
parent_asin, user_id, timestamp (Unix MILLISECONDS), helpful_vote,
verified_purchase. We use parent_asin as item_id (it's the
product-level ID; asin is the variant-level ID and would fragment a
single product across colors/sizes).
"""

from __future__ import annotations

import pandas as pd


def load_amazon_category(category: str = "Video_Games") -> pd.DataFrame:
    from datasets import load_dataset  # imported lazily; only needed here

    config_name = f"raw_review_{category}"
    ds = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023", config_name, trust_remote_code=True
    )
    df = ds["full"].to_pandas()
    df = df.rename(columns={"parent_asin": "item_id"})
    # Amazon timestamps are Unix MILLISECONDS -- convert to seconds so
    # both datasets share a timestamp unit throughout the pipeline.
    df["timestamp"] = (df["timestamp"] // 1000).astype("int64")
    return df[["user_id", "item_id", "timestamp", "rating"]]
