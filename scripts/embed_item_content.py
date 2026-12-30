"""
Encode every catalog item's text into a frozen embedding
matrix aligned with catalog_idx (row 0 = PAD = zeros).

Encoder: BAAI/bge-small-en-v1.5 by default, a general-purpose English
sentence encoder. We deliberately avoid BLaIR (Hou et al. 2024), the
encoder released with Amazon Reviews 2023: it was pretrained on that
dataset's reviews, including the test period, so it could carry
test-period information about items into the model.

Items with no text get the ZERO vector (flagged in the metadata file)
rather than an embedding of the empty string, so the model sees
"nothing known" instead of a meaningless but confident vector.

Writes <out>.npy (float32, N x d) and <out>.json (encoder, dim, counts).

    python scripts/embed_item_content.py \
        --content data/processed/movielens/item_content.parquet \
        --out data/processed/movielens/item_emb --device auto

--encoder hash-test gives deterministic pseudo-embeddings from a hash of
the text. It lets the pipeline be tested without network access and must not be
used for results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def hash_embeddings(texts: list, dim: int = 32) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for k, t in enumerate(texts):
        seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "little")
        v = np.random.default_rng(seed).normal(size=dim)
        out[k] = v / np.linalg.norm(v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--content", required=True)
    parser.add_argument("--out", required=True, help="output path without extension")
    parser.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    frame = pd.read_parquet(args.content).sort_values("catalog_idx")
    rows = np.where(frame["has_text"].to_numpy())[0]
    texts = frame["text"].to_numpy()[rows].tolist()
    print(f"Encoding {len(texts):,} item texts with {args.encoder}...")

    if args.encoder == "hash-test":
        print("  WARNING: hash-test encoder -- for pipeline tests only, never for results")
        vecs = hash_embeddings(texts)
    else:
        import torch
        from sentence_transformers import SentenceTransformer

        device = args.device
        if device == "auto":
            device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
        enc = SentenceTransformer(args.encoder, device=device)
        vecs = enc.encode(texts, batch_size=args.batch_size, normalize_embeddings=True,
                          show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    emb = np.zeros((len(frame), vecs.shape[1]), dtype=np.float32)
    emb[rows] = vecs
    emb[0] = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out.with_suffix(".npy"), emb)
    meta = {"encoder": args.encoder, "dim": int(emb.shape[1]), "n_items_incl_pad": int(len(frame)),
            "n_with_text": int(len(rows)), "n_without_text_zero_vector": int(len(frame) - 1 - len(rows))}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
