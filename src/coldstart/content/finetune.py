"""
Domain-adapted text encoder for the content-aware model.

Before embedding items, the sentence encoder is fine-tuned so that a
user's recent history, as text, lands close to the text of the item the
user chose next. Contrastive pairs:

    query    = texts of the user's last k items, oldest first, " | "-joined
    positive = text of the item chosen next
    negatives = the other positives in the batch (in-batch negatives)

LEAKAGE. Pairs come ONLY from the training window, and every query and
positive item must be a training-window item (checked, not assumed). So
items first seen after training -- including every zero-shot test item
-- never influence the encoder; if their text becomes informative after
fine-tuning, it is because the encoder learned what text predicts
interest, not because it saw those items. Validation pairs are the last
val_frac of the training window by time: they check that fine-tuning
learned something without touching calibration or test data.

FALSE NEGATIVES. Popular items often appear more than once in a batch.
Their duplicate pairs are masked out of the softmax, so the loss never
pushes a query away from a copy of its own positive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def build_contrastive_pairs(train_df: pd.DataFrame, catalog, texts: dict, k_hist: int = 5, n_pairs: int = 300_000,
                            n_val: int = 2000, val_frac: float = 0.05, max_item_chars: int = 256, seed: int = 0):
    """
    Returns (train_pairs, val_pairs, info). Each pair is (query_text,
    positive_text, positive_catalog_idx). Only rows with at least one
    earlier item of the same user are eligible; rows in the last val_frac
    of the training window (by time) are validation, the rest training.
    """
    df = train_df[["user_id", "item_id", "timestamp"]].sort_values(["user_id", "timestamp"], kind="mergesort")
    items = np.array([catalog.encode(i) for i in df["item_id"].to_numpy()], dtype=np.int64)
    ts = df["timestamp"].to_numpy()
    pos_in_user = df.groupby("user_id", sort=False).cumcount().to_numpy()
    if not np.all(catalog.in_train[items]):
        raise AssertionError("a training-window item is not marked in_train in the catalog")
    has_text = np.array([bool(texts.get(int(i), "")) for i in range(catalog.n_items)])
    cutoff = np.quantile(train_df["timestamp"].to_numpy(), 1 - val_frac)
    eligible = (pos_in_user >= 1) & has_text[items]
    rng = np.random.default_rng(seed)
    tr_idx = np.where(eligible & (ts < cutoff))[0]
    va_idx = np.where(eligible & (ts >= cutoff))[0]
    tr_idx = tr_idx if len(tr_idx) <= n_pairs else rng.choice(tr_idx, n_pairs, replace=False)
    va_idx = va_idx if len(va_idx) <= n_val else rng.choice(va_idx, n_val, replace=False)

    def make(rows):
        out = []
        for r in rows:
            start = r - min(k_hist, pos_in_user[r])
            hist = items[start:r]
            query = " | ".join(texts.get(int(i), "")[:max_item_chars] for i in hist if texts.get(int(i), ""))
            if query:
                out.append((query, texts[int(items[r])], int(items[r])))
        return out

    train_pairs, val_pairs = make(tr_idx), make(va_idx)
    seen = set()
    for rows in (tr_idx, va_idx):
        for r in rows:
            seen.update(int(i) for i in items[r - min(k_hist, pos_in_user[r]):r + 1])
    if any(not catalog.in_train[i] for i in seen):
        raise AssertionError("fine-tuning would see an item first observed after training")
    info = {"n_train_pairs": len(train_pairs), "n_val_pairs": len(val_pairs), "val_cutoff_timestamp": float(cutoff),
            "n_distinct_items_seen": len(seen), "all_items_seen_are_training_window_items": True}
    return train_pairs, val_pairs, info


def info_nce_loss(query_emb: torch.Tensor, pos_emb: torch.Tensor, pos_ids: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
    """In-batch contrastive loss on normalized embeddings, with pairs whose
    positive is the SAME item masked out as negatives."""
    logits = scale * query_emb @ pos_emb.t()
    dup = (pos_ids.unsqueeze(0) == pos_ids.unsqueeze(1)) & ~torch.eye(len(pos_ids), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(dup, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(pos_ids), device=logits.device))


@torch.no_grad()
def retrieval_accuracy(query_emb: torch.Tensor, pos_emb: torch.Tensor, pos_ids: torch.Tensor, ks=(1, 10)) -> dict:
    """
    Each query ranks all validation positives (duplicates of one item count
    as one candidate). With g candidates scoring strictly higher than the
    true item and t others tied with it, the true item's rank is uniform on
    g..g+t under random tie-breaking, so

        acc@k             = E[hit@k] = clip((k - g) / (t + 1), 0, 1)   (the fair measure)
        acc@k_pessimistic = 1[g + t < k]                               (every tie ranked above)

    Collapsed embeddings (every text mapped to one vector) give acc@k = k / n,
    i.e. random guessing -- NOT perfect retrieval, which a strict comparison
    would report. The pessimistic bound flags collapse outright, while the
    expected value stays fair when distinct items share identical text.
    """
    uniq, inverse = torch.unique(pos_ids, return_inverse=True)
    cand = torch.zeros(len(uniq), pos_emb.shape[1], dtype=pos_emb.dtype, device=pos_emb.device)
    cand[inverse] = pos_emb  # identical texts give identical embeddings, so any copy will do
    scores = query_emb @ cand.t()
    own = scores.gather(1, inverse.unsqueeze(1))
    g = (scores > own).sum(1).double()
    t = (scores == own).sum(1).double() - 1  # ties other than the true item itself
    out = {"n_candidates": int(len(uniq))}
    for k in ks:
        out[f"acc@{k}"] = float(((k - g) / (t + 1)).clamp(0, 1).mean())
        out[f"acc@{k}_pessimistic"] = float(((g + t) < k).double().mean())
    return out


def st_forward(model, texts: list, device) -> torch.Tensor:
    """Normalized embeddings WITH gradients from a SentenceTransformer. Uses
    preprocess() where available (sentence-transformers >= 6) and tokenize()
    otherwise, so it works across library versions."""
    prep = getattr(model, "preprocess", None) or model.tokenize
    feats = prep(texts)
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)
