"""
Tests for the content-aware pipeline. Run with:
    pytest -q tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.content.catalog import ItemCatalog  # noqa: E402
from coldstart.content.content_data import (  # noqa: E402
    ContentTrainDataset,
    availability_mask,
    batched_available_stats,
    masked_probs,
)
from coldstart.content.content_sasrec import ContentSASRec  # noqa: E402
from coldstart.content.item_text import AMAZON_FORBIDDEN_FIELDS, amazon_text, movielens_text  # noqa: E402
from coldstart.model.dataset import build_user_sequences  # noqa: E402


def _splits(ids_are_str=False):
    f = (lambda i: f"B{i:03d}") if ids_are_str else (lambda i: i)
    train = pd.DataFrame({"user_id": [1, 1, 2, 2], "item_id": [f(10), f(11), f(10), f(12)], "timestamp": [1, 2, 3, 4]})
    calib = pd.DataFrame({"user_id": [1, 3], "item_id": [f(13), f(11)], "timestamp": [5, 6]})
    test = pd.DataFrame({"user_id": [2, 3], "item_id": [f(14), f(13)], "timestamp": [7, 8]})
    return train, calib, test, f


# ------------------------------------------------------------------ catalog

@pytest.mark.parametrize("ids_are_str", [False, True])
def test_catalog_first_seen_and_training_membership(ids_are_str):
    train, calib, test, f = _splits(ids_are_str)
    cat = ItemCatalog.build(train, calib, test)
    assert cat.n_items == 6 and cat.item_ids[0] is None and np.isposinf(cat.first_ts[0])
    assert cat.first_ts[cat.encode(f(13))] == 5 and cat.first_ts[cat.encode(f(14))] == 7
    assert cat.in_train[cat.encode(f(12))] and not cat.in_train[cat.encode(f(13))]
    with pytest.raises(KeyError):
        cat.encode(f(99))  # never silently maps to an UNK token


@pytest.mark.parametrize("ids_are_str", [False, True])
def test_catalog_roundtrips_through_parquet(tmp_path, ids_are_str):
    train, calib, test, f = _splits(ids_are_str)
    cat = ItemCatalog.build(train, calib, test)
    cat.to_frame().to_parquet(tmp_path / "c.parquet")
    back = ItemCatalog.from_frame(pd.read_parquet(tmp_path / "c.parquet"))
    for item in (f(10), f(13), f(14)):
        assert back.encode(item) == cat.encode(item)
    assert np.array_equal(back.first_ts, cat.first_ts) and np.array_equal(back.in_train, cat.in_train)


# ------------------------------------------------------------------ item text

def test_movielens_text_uses_title_and_genres_only():
    assert movielens_text("Toy Story (1995)", "Adventure|Animation") == "Toy Story (1995). Genres: Adventure, Animation."
    assert movielens_text("Unknown (2001)", "(no genres listed)") == "Unknown (2001)."


def test_amazon_text_never_reads_interaction_derived_fields():
    record = {"title": "Space Game", "store": "Acme", "categories": ["Video Games", "PC"],
              "features": ["Co-op"], "description": ["A game in space."],
              "average_rating": 4.9, "rating_number": 12345, "bought_together": ["X"],
              "details": '{"Best Sellers Rank": 7}', "price": "59.99"}
    text = amazon_text(record)
    assert "Space Game" in text and "Co-op" in text and "A game in space." in text
    for leaked in ("4.9", "12345", "Best Sellers", "59.99"):
        assert leaked not in text
    assert set(AMAZON_FORBIDDEN_FIELDS) >= {"average_rating", "rating_number", "details", "bought_together"}


# ------------------------------------------------------------------ model

def _model(n=8, d_text=6, id_dropout=0.5, seed=0):
    torch.manual_seed(seed)
    content = torch.randn(n, d_text)
    content[0] = 0
    has_id = torch.tensor([False, True, True, True, False, False, False, False])[:n]
    return ContentSASRec(content, has_id, maxlen=5, d_model=8, num_blocks=1, num_heads=1, dropout=0.0,
                         id_dropout=id_dropout)


def test_unseen_items_get_distinct_scores():
    # two items never seen in training (4 and 5)
    # must NOT share a score the way UNK-mapped items did
    m = _model().eval()
    logits = m.score_all_items(torch.tensor([[0, 0, 1, 2, 3]]))
    assert logits[0, 4] != logits[0, 5]


def test_pad_vector_is_zero_and_eval_is_deterministic():
    m = _model().eval()
    assert torch.all(m.item_vectors(torch.tensor([0])) == 0)
    h = torch.tensor([[0, 1, 2, 4, 5]])
    assert torch.equal(m.score_all_items(h), m.score_all_items(h))


def test_items_without_id_never_use_or_train_the_id_table():
    m = _model(id_dropout=0.0).train()
    unseen = torch.tensor([4, 5])
    m.item_vectors(unseen).sum().backward()
    assert m.id_emb.weight.grad[4:6].abs().sum() == 0      # no gradient reaches them
    m.zero_grad()
    m.item_vectors(torch.tensor([1, 2])).sum().backward()
    assert m.id_emb.weight.grad[1:3].abs().sum() > 0       # known items do use their IDs


def test_id_dropout_hides_ids_in_training_only():
    m = _model(id_dropout=1.0)
    known = torch.tensor([1, 2, 3])
    content_only = m.proj(m.content[known])
    assert torch.allclose(m.train().item_vectors(known), content_only)          # every ID dropped
    assert not torch.allclose(m.eval().item_vectors(known), content_only)       # IDs used at eval


# ------------------------------------------------------------------ training data

def test_negatives_come_only_from_training_items():
    train, calib, test, _ = _splits()
    cat = ItemCatalog.build(train, calib, test)
    seqs = build_user_sequences(train, cat)
    pool = np.where(cat.in_train)[0]
    ds = ContentTrainDataset(seqs, pool, maxlen=5, seed=0)
    for _ in range(50):
        for _, pos, neg in ds.examples:
            assert cat.in_train[neg] and neg != pos


# ------------------------------------------------------------------ availability-aware scoring

def test_unavailable_items_get_zero_probability():
    first_ts = torch.tensor([np.inf, 1, 2, 5, 9], dtype=torch.float64)
    avail = availability_mask(torch.tensor([4.0, 9.0], dtype=torch.float64), first_ts)
    assert avail.tolist() == [[False, True, True, False, False], [False, True, True, True, True]]
    p = masked_probs(torch.zeros(2, 5), avail)
    assert torch.all(p[~avail] == 0) and torch.allclose(p.sum(1), torch.ones(2))


def test_available_stats_match_bruteforce_and_reject_leakage():
    m = _model().eval()
    hist = torch.tensor([[0, 0, 0, 1, 2], [0, 0, 1, 2, 3], [0, 1, 2, 3, 4]])
    target = torch.tensor([3, 4, 5])
    first_ts = np.array([np.inf, 0, 0, 1, 2, 3, 5, 8], dtype=np.float64)
    row_ts = np.array([1.0, 2.0, 3.0])
    aps, r, n_avail = batched_available_stats(m, hist, target, row_ts, first_ts, torch.device("cpu"), 2)
    for i in range(3):
        avail = (first_ts <= row_ts[i]) & (np.arange(8) != 0)
        p = torch.softmax(m.score_all_items(hist[i:i + 1])[0].masked_fill(~torch.tensor(avail), float("-inf")), 0).detach().double().numpy()
        pt = p[target[i]]
        assert n_avail[i] == avail.sum()
        assert abs(aps[i] - p[p >= pt].sum()) < 1e-6  # float32 softmax: batch shape changes the last digit
        assert r[i] == (p > pt).sum() + 1
    with pytest.raises(AssertionError):  # a true item from the future must be caught
        batched_available_stats(m, hist[:1], torch.tensor([7]), np.array([1.0]), first_ts, torch.device("cpu"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


def test_amazon_texts_from_jsonl_read_only_allowed_fields(tmp_path):
    import json
    from coldstart.content.item_text import amazon_item_texts

    recs = [{"parent_asin": "A1", "title": "Space Game", "features": ["Co-op"], "average_rating": 4.9,
             "rating_number": 12345, "details": {"Best Sellers Rank": 7}, "price": "59.99"},
            {"parent_asin": "A2", "title": "Kart Racer", "store": "Acme", "categories": ["Video Games"]},
            {"title": "no asin, skipped"}]
    path = tmp_path / "Video_Games.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n\n")
    texts = amazon_item_texts("Video_Games", meta_path=str(path))  # local file: no network, no datasets library
    assert set(texts) == {"A1", "A2"}
    assert "Space Game" in texts["A1"] and "Co-op" in texts["A1"]
    for leaked in ("4.9", "12345", "Best Sellers", "59.99"):
        assert leaked not in texts["A1"]
    assert "Acme" in texts["A2"] and "Video Games" in texts["A2"]


def test_amazon_texts_from_parquet_shards_read_only_allowed_fields(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from coldstart.content.item_text import amazon_item_texts

    shard_dir = tmp_path / "raw_meta_Video_Games"
    shard_dir.mkdir()
    rows = [{"parent_asin": "A1", "title": "Space Game", "store": "Acme", "categories": ["Video Games", "PC"],
             "features": ["Co-op"], "description": ["A game in space."], "average_rating": 4.9,
             "rating_number": 12345, "details": "Best Sellers Rank 7", "price": "59.99"},
            {"parent_asin": "A2", "title": "Kart Racer", "store": None, "categories": [], "features": [],
             "description": [], "average_rating": 3.0, "rating_number": 5, "details": "", "price": None}]
    pq.write_table(pa.Table.from_pylist(rows[:1]), shard_dir / "full-00000-of-00002.parquet")
    pq.write_table(pa.Table.from_pylist(rows[1:]), shard_dir / "full-00001-of-00002.parquet")
    texts = amazon_item_texts("Video_Games", meta_path=str(shard_dir))
    assert set(texts) == {"A1", "A2"}
    assert "Space Game" in texts["A1"] and "Video Games, PC" in texts["A1"] and "Co-op" in texts["A1"]
    for leaked in ("4.9", "12345", "Best Sellers", "59.99"):
        assert leaked not in texts["A1"]
    assert texts["A2"] == "Kart Racer."


def test_choose_meta_files_discovers_the_layout():
    from coldstart.content.item_text import choose_meta_files

    parquet_layout = ["README.md", "raw_meta_Video_Games/full-00001-of-00002.parquet",
                      "raw_meta_Video_Games/full-00000-of-00002.parquet", "raw_meta_Toys_and_Games/full-00000-of-00005.parquet",
                      "raw_review_Video_Games/full-00000-of-00003.parquet"]
    assert choose_meta_files(parquet_layout, "Video_Games") == (
        "parquet", ["raw_meta_Video_Games/full-00000-of-00002.parquet", "raw_meta_Video_Games/full-00001-of-00002.parquet"])
    assert choose_meta_files(["raw/meta_categories/Video_Games.jsonl", "raw/review_categories/Video_Games.jsonl"],
                             "Video_Games") == ("jsonl", ["raw/meta_categories/Video_Games.jsonl"])
    assert choose_meta_files(["raw/meta_categories/meta_Video_Games.jsonl"], "Video_Games")[0] == "jsonl"
    with pytest.raises(FileNotFoundError, match="raw_review_Video_Games"):  # reviews are never mistaken for metadata
        choose_meta_files(["raw_review_Video_Games/full-00000-of-00003.parquet"], "Video_Games")
