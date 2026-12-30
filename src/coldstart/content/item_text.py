"""
Item text for the content-aware model, built only from fields
that describe the item itself and do not depend on how users interacted
with it over time.

MovieLens-25M (movies.csv): title (including release year) and genres.
  Excluded: the tag genome and user tags -- both are computed from user
  behavior across the whole timeline, so they would leak future signal
  about test-period items.

Amazon Reviews 2023 (raw_meta_<category>): title, store, categories,
features and description.
  Excluded: average_rating, rating_number and bought_together (computed
  from interactions, including test-period ones), details (holds sales
  rank, i.e. popularity), price (a 2023 snapshot), and images/videos.

Texts are truncated to max_chars; the encoder truncates again to its own
token limit.
"""

from __future__ import annotations

import pandas as pd

AMAZON_ALLOWED_FIELDS = ("title", "store", "categories", "features", "description")
AMAZON_FORBIDDEN_FIELDS = ("average_rating", "rating_number", "bought_together", "details", "price")


def _join(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(v).strip() for v in value if v is not None and str(v).strip())
    try:  # numpy arrays / pyarrow lists from a parquet-backed dataset
        import numpy as np

        if isinstance(value, np.ndarray):
            return " ".join(str(v).strip() for v in value.tolist() if v is not None and str(v).strip())
    except ImportError:
        pass
    return str(value).strip()


def movielens_text(title: str, genres: str) -> str:
    title = (title or "").strip()
    genre_list = [g for g in (genres or "").split("|") if g and g != "(no genres listed)"]
    return f"{title}. Genres: {', '.join(genre_list)}." if genre_list else f"{title}."


def movielens_item_texts(movies_csv: str) -> dict:
    movies = pd.read_csv(movies_csv, usecols=["movieId", "title", "genres"])
    return {int(r.movieId): movielens_text(r.title, r.genres) for r in movies.itertuples(index=False)}


def amazon_text(record: dict, max_chars: int = 2000) -> str:
    """Only AMAZON_ALLOWED_FIELDS are read; everything else in the record is ignored."""
    parts = []
    title = _join(record.get("title"))
    if title:
        parts.append(title + ".")
    store = _join(record.get("store"))
    if store:
        parts.append(f"Store: {store}.")
    cats = record.get("categories")
    cats = _join(cats) if not isinstance(cats, (list, tuple)) else ", ".join(str(c) for c in cats if c)
    if cats:
        parts.append(f"Categories: {cats}.")
    feats = _join(record.get("features"))
    if feats:
        parts.append(f"Features: {feats}")
    desc = _join(record.get("description"))
    if desc:
        parts.append(f"Description: {desc}")
    return " ".join(parts)[:max_chars]


AMAZON_REPO = "McAuley-Lab/Amazon-Reviews-2023"


def choose_meta_files(repo_files: list, category: str) -> tuple:
    """
    Picks the metadata files for `category` from a listing of the dataset
    repository, WITHOUT assuming a layout. The repository has moved its
    metadata before (JSON-lines under raw/meta_categories/ in early 2024,
    Parquet shards under raw_meta_<category>/ after the Dec 2024
    conversion), so the layout is discovered, not hard-coded.

    Returns ("parquet", [shard paths]) or ("jsonl", [path]); raises
    FileNotFoundError listing every file that mentions the category.
    """
    parquet = sorted(f for f in repo_files if f.startswith(f"raw_meta_{category}/") and f.endswith(".parquet"))
    if parquet:
        return "parquet", parquet
    names = {f"{category}.jsonl", f"meta_{category}.jsonl"}
    jsonl = sorted(f for f in repo_files if "meta" in f and f.split("/")[-1] in names)
    if jsonl:
        return "jsonl", jsonl[:1]
    near = [f for f in repo_files if category in f]
    raise FileNotFoundError(f"no metadata files for {category!r} in {AMAZON_REPO}; files mentioning it: {near[:30]}")


def _records_from_parquet(paths: list):
    import pyarrow.parquet as pq

    for path in paths:
        present = set(pq.read_schema(path).names)
        cols = ["parent_asin", *[c for c in AMAZON_ALLOWED_FIELDS if c in present]]
        for rec in pq.read_table(path, columns=cols).to_pylist():
            yield rec


def _records_from_jsonl(path: str):
    import json

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def amazon_item_texts(category: str, max_chars: int = 2000, meta_path: str | None = None) -> dict:
    """
    Item texts for one Amazon category, read straight from the dataset
    repository's files -- NOT through datasets.load_dataset, which no
    longer runs this dataset's loading script under datasets>=4.0 (see
    coldstart.preprocessing.amazon).

    meta_path: a local copy instead of downloading -- a .jsonl file, a
    .parquet file, or a directory of .parquet shards. From every record,
    only parent_asin and AMAZON_ALLOWED_FIELDS are read.
    """
    from pathlib import Path

    if meta_path is None:
        from huggingface_hub import HfApi, hf_hub_download

        kind, files = choose_meta_files(HfApi().list_repo_files(AMAZON_REPO, repo_type="dataset"), category)
        print(f"  downloading {len(files)} {kind} metadata file(s): {files[0]}{' ...' if len(files) > 1 else ''}")
        paths = [hf_hub_download(AMAZON_REPO, f, repo_type="dataset") for f in files]
    else:
        p = Path(meta_path)
        if p.is_dir():
            kind, paths = "parquet", sorted(str(x) for x in p.glob("*.parquet"))
        else:
            kind, paths = ("parquet" if p.suffix == ".parquet" else "jsonl"), [str(p)]
        if not paths:
            raise FileNotFoundError(f"no metadata files at {meta_path}")
    records = _records_from_parquet(paths) if kind == "parquet" else _records_from_jsonl(paths[0])

    texts = {}
    for rec in records:
        asin = rec.get("parent_asin")
        if asin:
            fields = {k: rec.get(k) for k in AMAZON_ALLOWED_FIELDS}
            texts[asin] = amazon_text({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in fields.items()},
                                      max_chars)
    return texts
