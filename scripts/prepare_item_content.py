"""
Build the open-vocabulary item catalog for one dataset and attach each
item's text (see coldstart.content.catalog and coldstart.content.item_text
for what is and is not allowed in).

Writes <data-dir>/item_content.parquet with one row per catalog index:
catalog_idx, item_id, first_ts, in_train, text, has_text.

Run from the repo root:

    python scripts/prepare_item_content.py --dataset movielens \
        --data-dir data/processed/movielens --movies-csv data/raw/ml-25m/movies.csv

    python scripts/prepare_item_content.py --dataset amazon \
        --data-dir data/processed/amazon_video_games --category Video_Games

--text-csv (columns item_id,text) supplies texts directly; it is used
for synthetic integration tests.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.content.catalog import ItemCatalog  # noqa: E402
from coldstart.content.item_text import amazon_item_texts, movielens_item_texts  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["movielens", "amazon", "custom"])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--movies-csv", default="data/raw/ml-25m/movies.csv")
    parser.add_argument("--category", default="Video_Games")
    parser.add_argument("--meta-path", default=None,
                        help="local metadata instead of downloading: a .jsonl file, a .parquet file, or a folder "
                             "of .parquet shards (default: find and download it from the dataset repository)")
    parser.add_argument("--text-csv", default=None, help="custom texts (item_id,text); tests only")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    out = Path(args.out) if args.out else data_dir / "item_content.parquet"

    print("Loading splits and building the catalog...")
    train = pd.read_parquet(data_dir / "train.parquet")
    calib = pd.read_parquet(data_dir / "calib.parquet")
    test = pd.read_parquet(data_dir / "test.parquet")
    catalog = ItemCatalog.build(train, calib, test)
    print(f"  {catalog.n_items - 1:,} items in the full timeline; {int(catalog.in_train.sum()):,} seen in training")

    print("Loading item text...")
    if args.dataset == "movielens":
        texts = movielens_item_texts(args.movies_csv)
    elif args.dataset == "amazon":
        texts = amazon_item_texts(args.category, meta_path=args.meta_path)
    else:
        if not args.text_csv:
            raise SystemExit("--dataset custom needs --text-csv")
        t = pd.read_csv(args.text_csv)
        texts = dict(zip(t["item_id"], t["text"]))

    frame = catalog.to_frame()
    frame["text"] = [texts.get(i, "") if k else "" for k, i in enumerate(frame["item_id"])]
    frame["text"] = frame["text"].fillna("").astype(str)
    frame["has_text"] = frame["text"].str.len() > 0
    frame.loc[0, "has_text"] = False

    real = frame.iloc[1:]
    print(f"  items with text: {int(real['has_text'].sum()):,} of {len(real):,} ({real['has_text'].mean():.1%})")
    print(f"    seen in training: {real.loc[real['in_train'], 'has_text'].mean():.1%}; "
          f"first seen after training: {real.loc[~real['in_train'], 'has_text'].mean():.1%}")
    has = dict(zip(frame["item_id"].iloc[1:], frame["has_text"].iloc[1:]))
    share = np.mean([has[i] for i in test["item_id"]])
    print(f"  test interactions whose item has text: {share:.1%}")
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
