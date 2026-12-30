"""
Tests for coldstart.content.finetune. Run with:
    pytest -q tests/
The last two tests need sentence-transformers and are skipped where it is
not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.content.catalog import ItemCatalog  # noqa: E402
from coldstart.content.finetune import (  # noqa: E402
    build_contrastive_pairs,
    info_nce_loss,
    retrieval_accuracy,
    st_forward,
)


def _world(rng, n_train=4000):
    """Training window over items 0..49; items 100..119 appear ONLY after training."""
    train = pd.DataFrame({"user_id": rng.integers(0, 60, n_train), "item_id": rng.integers(0, 50, n_train),
                          "timestamp": np.sort(rng.integers(0, 1_000_000, n_train))})
    calib = pd.DataFrame({"user_id": rng.integers(0, 60, 300), "item_id": rng.integers(100, 120, 300),
                          "timestamp": rng.integers(1_000_001, 1_100_000, 300)})
    test = pd.DataFrame({"user_id": rng.integers(0, 60, 300), "item_id": rng.integers(100, 120, 300),
                         "timestamp": rng.integers(1_100_001, 1_200_000, 300)})
    cat = ItemCatalog.build(train, calib, test)
    texts = {cat.encode(i): f"item {i}" for i in list(range(50)) + list(range(100, 120))}
    return train, cat, texts


def test_pairs_never_touch_items_first_seen_after_training():
    rng = np.random.default_rng(0)
    train, cat, texts = _world(rng)
    tr, va, info = build_contrastive_pairs(train, cat, texts, k_hist=3, n_pairs=10_000, n_val=500)
    later = {cat.encode(i) for i in range(100, 120)}
    for q, p, pid in tr + va:
        assert pid not in later and cat.in_train[pid]
        for later_item in range(100, 120):
            assert f"item {later_item}" not in q.split(" | ")
    assert info["all_items_seen_are_training_window_items"]


def test_validation_is_the_latest_part_of_training_and_queries_are_ordered():
    rng = np.random.default_rng(1)
    train, cat, texts = _world(rng)
    tr, va, info = build_contrastive_pairs(train, cat, texts, k_hist=2, n_pairs=10_000, n_val=10_000, val_frac=0.1)
    cutoff = info["val_cutoff_timestamp"]
    assert abs(cutoff - np.quantile(train["timestamp"], 0.9)) < 1e-9
    assert len(va) > 0 and len(tr) > len(va)
    # rebuild one query by hand: the 2 items before a row, oldest first
    df = train.sort_values(["user_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    u = df["user_id"].iloc[10]
    rows = df[df["user_id"] == u]
    items = rows["item_id"].tolist()
    expected = " | ".join(f"item {i}" for i in items[1:3])
    assert any(q == expected for q, _, _ in tr + va)
    assert all(len(q.split(" | ")) <= 2 for q, _, _ in tr + va)


def test_pairs_skip_positives_without_text_and_catch_bad_catalogs():
    rng = np.random.default_rng(2)
    train, cat, texts = _world(rng)
    texts = {k: v for k, v in texts.items() if v != "item 7"}  # item 7 has no text
    tr, va, _ = build_contrastive_pairs(train, cat, texts, n_pairs=10_000, n_val=500)
    assert all(p != "item 7" and pid != cat.encode(7) for _, p, pid in tr + va)
    cat.in_train[cat.encode(3)] = False  # corrupt the catalog: a training item marked as unseen
    with pytest.raises(AssertionError):
        build_contrastive_pairs(train, cat, texts)


def test_loss_masks_duplicate_positives_exactly():
    torch.manual_seed(0)
    q = F.normalize(torch.randn(4, 8), dim=-1)
    p = F.normalize(torch.randn(4, 8), dim=-1)
    ids = torch.tensor([5, 9, 5, 2])  # rows 0 and 2 share an item
    logits = 20 * q @ p.t()
    logits[0, 2] = logits[2, 0] = float("-inf")
    expected = F.cross_entropy(logits, torch.arange(4))
    assert torch.allclose(info_nce_loss(q, p, ids), expected)
    no_dup = torch.tensor([1, 2, 3, 4])
    assert torch.allclose(info_nce_loss(q, p, no_dup), F.cross_entropy(20 * q @ p.t(), torch.arange(4)))


def test_retrieval_accuracy_handles_duplicates():
    e = torch.eye(3)
    q = torch.stack([e[0], e[1], e[2], e[0]])
    p = torch.stack([e[0], e[1], e[2], e[0]])
    ids = torch.tensor([10, 11, 12, 10])  # item 10 appears twice: one candidate, two queries
    out = retrieval_accuracy(q, p, ids)
    assert out["acc@1"] == 1.0 and out["n_candidates"] == 3
    q_bad = torch.stack([e[1], e[0], e[2], e[0]])  # first two queries point at the wrong item
    assert retrieval_accuracy(q_bad, p, ids)["acc@1"] == 0.5


def test_collapsed_embeddings_score_as_random_guessing_not_perfect():
    # identical embeddings for every text must NOT look like perfect retrieval
    q = torch.ones(5, 4) / 2
    p = torch.ones(5, 4) / 2
    out = retrieval_accuracy(q, p, torch.arange(5))
    assert abs(out["acc@1"] - 1 / 5) < 1e-12           # expected accuracy of a random pick among 5
    assert out["acc@1_pessimistic"] == 0.0              # the collapse alarm
    assert out["acc@10"] == 1.0                         # 5 candidates all fit in a top-10 list


def test_ties_between_distinct_items_are_shared_fairly():
    # 4 distinct items, two pairs with identical embeddings: a perfect-up-to-ties model
    e0, e1 = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    q = torch.stack([e0, e0, e1, e1])
    p = torch.stack([e0, e0, e1, e1])
    out = retrieval_accuracy(q, p, torch.arange(4))
    assert abs(out["acc@1"] - 0.5) < 1e-12              # right group, then a coin flip
    assert out["acc@1_pessimistic"] == 0.0


def _tiny_st(tmp_path):
    pytest.importorskip("sentence_transformers")
    from sentence_transformers import SentenceTransformer, models  # submodule: import by name, not as an attribute
    from transformers import BertConfig, BertModel

    from tokenizers import Tokenizer, normalizers, pre_tokenizers, processors
    from tokenizers import models as tm
    from transformers import PreTrainedTokenizerFast

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "item", "|", "."] + [str(i) for i in range(10)]
    vocab = {w: i for i, w in enumerate(words)}
    # built with the tokenizers library: BertTokenizerFast(vocab_file=...) silently drops the vocabulary in
    # recent transformers versions, mapping every word to [UNK]
    tk = Tokenizer(tm.WordPiece(vocab, unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    assert "[UNK]" not in tok.tokenize("item 3 | item 4")  # the stand-in must actually see the text
    d = tmp_path / "bert"
    tok.save_pretrained(str(d))
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(words), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=64)).save_pretrained(str(d))
    tr = models.Transformer(str(d), max_seq_length=32)
    pool = models.Pooling(tr.get_word_embedding_dimension(), pooling_mode="cls")
    return SentenceTransformer(modules=[tr, pool, models.Normalize()], device="cpu")


def test_st_forward_gives_normalized_embeddings_with_gradients(tmp_path):
    m = _tiny_st(tmp_path)
    emb = st_forward(m, ["item 1 | item 2", "item 3"], "cpu")
    assert emb.requires_grad and torch.allclose(emb.norm(dim=1), torch.ones(2), atol=1e-5)
    emb.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_st_forward_falls_back_to_tokenize_on_older_versions(tmp_path):
    m = _tiny_st(tmp_path)

    class OldAPI:  # an older sentence-transformers exposing only tokenize()
        def __init__(self, inner):
            self.inner = inner

        def tokenize(self, texts):
            return (getattr(self.inner, "preprocess", None) or self.inner.tokenize)(texts)

        def __call__(self, feats):
            return self.inner(feats)

    old = OldAPI(m)
    assert not hasattr(old, "preprocess")
    assert torch.allclose(st_forward(old, ["item 4"], "cpu"), st_forward(m, ["item 4"], "cpu"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
