"""
Reads a processed dataset's calib/test parquet files and prints the
per-bucket sample-count table -- used to check whether the zero_shot /
cold buckets are populated enough to measure coverage reliably.

Run:
    python scripts/report_bucket_counts.py --data-dir data/processed/movielens
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    print(f"=== {data_dir} ===")
    for split_name, df in [("calib", calib_df), ("test", test_df)]:
        print(f"\n--- {split_name} (n={len(df):,}) ---")
        for axis in ["user_coldness_bucket", "item_coldness_bucket"]:
            counts = df[axis].value_counts()
            pct = (counts / len(df) * 100).round(1)
            table = pd.DataFrame({"count": counts, "pct": pct})
            print(f"\n{axis}:")
            print(table.to_string())

    print("\n--- cross-tab: test user_coldness_bucket x item_coldness_bucket ---")
    print(pd.crosstab(test_df["user_coldness_bucket"], test_df["item_coldness_bucket"]))


if __name__ == "__main__":
    main()
