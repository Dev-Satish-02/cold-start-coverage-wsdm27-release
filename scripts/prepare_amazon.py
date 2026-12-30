"""
Data pipeline for Amazon Reviews 2023 (default category: Video_Games):
  load -> add leakage-safe coldness -> temporal split -> bucket by
  coldness (user and item, separately) -> save parquet -> report counts.

Run from the repo root (downloads the dataset via the `datasets`
library on first run):

    python scripts/prepare_amazon.py \
        --category Video_Games \
        --out-dir data/processed/amazon_video_games
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.preprocessing.amazon import load_amazon_category  # noqa: E402
from coldstart.splits import (  # noqa: E402
    add_running_coldness,
    assign_coldness_buckets,
    temporal_split,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="Video_Games")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--calib-frac", type=float, default=0.15)
    parser.add_argument("--n-buckets", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Amazon Reviews 2023 ({args.category})...")
    df = load_amazon_category(args.category)
    print(f"  {len(df):,} interactions, {df['user_id'].nunique():,} users, "
          f"{df['item_id'].nunique():,} items")

    df = add_running_coldness(df)
    train_df, calib_df, test_df = temporal_split(
        df, args.train_frac, args.calib_frac
    )

    calib_df, test_df, user_edges = assign_coldness_buckets(
        calib_df, test_df, "user_coldness",
        n_buckets=args.n_buckets, bucket_col="user_coldness_bucket",
    )
    calib_df, test_df, item_edges = assign_coldness_buckets(
        calib_df, test_df, "item_coldness",
        n_buckets=args.n_buckets, bucket_col="item_coldness_bucket",
    )

    train_df.to_parquet(out_dir / "train.parquet")
    calib_df.to_parquet(out_dir / "calib.parquet")
    test_df.to_parquet(out_dir / "test.parquet")

    print(f"\ntrain={len(train_df):,}  calib={len(calib_df):,}  test={len(test_df):,}")
    print(f"user_coldness edges (from calib): {user_edges}")
    print(f"item_coldness edges (from calib): {item_edges}")
    print("\ncalib user_coldness_bucket counts:")
    print(calib_df["user_coldness_bucket"].value_counts())
    print("\ncalib item_coldness_bucket counts:")
    print(calib_df["item_coldness_bucket"].value_counts())
    print("\ntest user_coldness_bucket counts:")
    print(test_df["user_coldness_bucket"].value_counts())
    print("\ntest item_coldness_bucket counts:")
    print(test_df["item_coldness_bucket"].value_counts())
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
