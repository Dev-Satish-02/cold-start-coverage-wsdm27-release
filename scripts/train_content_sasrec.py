"""
Train the content-aware SASRec (coldstart.content.content_sasrec).

Mirrors scripts/train_sasrec.py so the two models differ only in where
item vectors come from: same BPR loss, optimizer, batch size, epochs,
architecture sizes, training window, and leave-last-out sanity check
(Recall@10 / NDCG@10 against 100 sampled negatives). Negatives, for
training and for the sanity check, come only from training-window items.

    python scripts/train_content_sasrec.py \
        --data-dir data/processed/movielens \
        --emb data/processed/movielens/item_emb.npy \
        --out-dir checkpoints/movielens_content_seed0 --seed 0 --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.content.catalog import ItemCatalog  # noqa: E402
from coldstart.content.content_data import ContentTrainDataset  # noqa: E402
from coldstart.content.content_sasrec import ContentSASRec  # noqa: E402
from coldstart.model.dataset import build_user_sequences, pad_left  # noqa: E402
from coldstart.model.sasrec import PAD_ID  # noqa: E402


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    return torch.device(requested)


@torch.no_grad()
def sanity_eval(model, holdout, neg_pool, device, k=10, num_negatives=100, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    hits, ndcg = [], []
    for hist, target in holdout:
        pool = neg_pool[neg_pool != target]
        cand = np.concatenate([[target], rng.choice(pool, size=min(num_negatives, len(pool)), replace=False)])
        logits = model.score_all_items(torch.tensor([hist], device=device))[0]
        scores = logits[torch.tensor(cand, device=device)]
        rank = int((scores > scores[0]).sum())
        hits.append(rank < k)
        ndcg.append(1.0 / np.log2(rank + 2) if rank < k else 0.0)
    model.train()
    return float(np.mean(hits)), float(np.mean(ndcg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--content", default=None, help="item_content.parquet (default: <data-dir>/item_content.parquet)")
    parser.add_argument("--emb", required=True, help="item embedding .npy from embed_item_content.py")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--maxlen", type=int, default=50)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--id-dropout", type=float, default=0.5,
                        help="probability of hiding a known item's ID during training (DropoutNet)")
    parser.add_argument("--eval-sample-users", type=int, default=2000)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    data_dir = Path(args.data_dir)
    content_path = Path(args.content) if args.content else data_dir / "item_content.parquet"

    print("Loading training window, catalog and item embeddings...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    catalog = ItemCatalog.from_frame(pd.read_parquet(content_path))
    emb = np.load(args.emb)
    if emb.shape[0] != catalog.n_items:
        raise ValueError(f"embedding rows {emb.shape[0]} != catalog size {catalog.n_items}")
    if np.any(emb[PAD_ID] != 0):
        raise ValueError("row 0 (PAD) of the embedding matrix must be zero")
    neg_pool = np.where(catalog.in_train)[0]
    print(f"  catalog {catalog.n_items - 1:,} items; {len(neg_pool):,} training items; text dim {emb.shape[1]}")

    sequences = build_user_sequences(train_df, catalog)
    rng = np.random.default_rng(args.seed)
    eligible = [u for u, s in sequences.items() if len(s) >= 2]
    chosen = rng.choice(len(eligible), size=min(args.eval_sample_users, len(eligible)), replace=False)
    holdout = [(pad_left(sequences[eligible[i]][:-1][-args.maxlen:], args.maxlen), sequences[eligible[i]][-1])
               for i in chosen]
    train_ds = ContentTrainDataset(sequences, neg_pool, maxlen=args.maxlen, seed=args.seed, exclude_last=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
                        generator=torch.Generator().manual_seed(args.seed))
    print(f"  {len(train_ds):,} training examples; sanity check on {len(holdout):,} users")

    model = ContentSASRec(torch.from_numpy(emb.copy()), torch.from_numpy(catalog.in_train.copy()), maxlen=args.maxlen,
                          d_model=args.d_model, num_blocks=args.num_blocks, num_heads=args.num_heads,
                          dropout=args.dropout, id_dropout=args.id_dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    print(f"Training on {device} for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, nb = time.time(), 0.0, 0
        for hist, pos, neg in loader:
            hist, pos, neg = hist.to(device), pos.to(device), neg.to(device)
            pl, nl = model(hist, pos, neg)
            loss = -torch.log(torch.sigmoid(pl - nl) + 1e-24).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            nb += 1
        rec, ndcg = sanity_eval(model, holdout, neg_pool, device, seed=args.seed)
        history.append({"epoch": epoch, "loss": total / max(nb, 1), "recall_at_k": rec, "ndcg_at_k": ndcg,
                        "seconds": time.time() - t0})
        print(f"epoch {epoch}/{args.epochs}  loss={total / max(nb, 1):.4f}  recall@10={rec:.4f}  ndcg@10={ndcg:.4f}  "
              f"({time.time() - t0:.1f}s)")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    meta_path = Path(args.emb).with_suffix(".json")
    config = {"model": "ContentSASRec", "n_items": catalog.n_items, "d_text": int(emb.shape[1]),
              "maxlen": args.maxlen, "d_model": args.d_model, "num_blocks": args.num_blocks,
              "num_heads": args.num_heads, "dropout": args.dropout, "id_dropout": args.id_dropout,
              "seed": args.seed, "emb": str(args.emb), "content": str(content_path),
              "encoder": json.loads(meta_path.read_text()).get("encoder") if meta_path.exists() else None}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "train_history.json").write_text(json.dumps(history, indent=2))
    print(f"\nSaved model, config, and training history to {out}/")


if __name__ == "__main__":
    main()
