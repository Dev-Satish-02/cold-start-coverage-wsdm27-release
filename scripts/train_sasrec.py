"""
Train SASRec on a processed dataset's train.parquet.

Trains on train_df ONLY (never calib/test -- those are reserved for
conformal calibration and coverage evaluation). Item vocabulary
is built from train_df alone too, so an item that first appears in
calib/test is a genuine UNK to the frozen model, exactly as a truly new
item would be at real serving time.

Run:

    python scripts/train_sasrec.py \
        --data-dir data/processed/movielens \
        --out-dir checkpoints/movielens \
        --device cuda:1

    python scripts/train_sasrec.py \
        --data-dir data/processed/amazon_video_games \
        --out-dir checkpoints/amazon_video_games \
        --device cuda:1
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.model.dataset import (  # noqa: E402
    ItemVocab,
    SASRecTrainDataset,
    build_leave_last_out_eval_set,
    build_user_sequences,
)
from coldstart.model.sasrec import PAD_ID, SASRec, UNK_ID  # noqa: E402


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        if not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU.")
            return torch.device("cpu")
        n = torch.cuda.device_count()
        # Uses the second GPU when there is one; override with --device.
        chosen = "cuda:1" if n > 1 else "cuda:0"
        print(f"Auto-selected device {chosen} ({n} GPU(s) visible).")
        return torch.device(chosen)
    return torch.device(requested)


@torch.no_grad()
def sanity_eval(
    model: SASRec,
    eval_examples: list,
    device: torch.device,
    num_items: int,
    num_negatives: int = 100,
    k: int = 10,
    seed: int = 0,
) -> dict:
    """
    For each (history, target) example, ranks the true target item
    against num_negatives randomly sampled items (excluding PAD/UNK and
    the target itself) and reports Recall@k / NDCG@k. This is a
    training-fit sanity check on a clean leave-last-out holdout from
    train_df, NOT the paper's actual coverage metric (see the conformal
    evaluation scripts, which use calib/test with the coldness buckets).
    """
    if not eval_examples:
        return {"n": 0, "recall_at_k": None, "ndcg_at_k": None}

    model.eval()
    rng = np.random.default_rng(seed)
    all_item_ids = np.arange(2, num_items)  # exclude PAD_ID=0, UNK_ID=1

    hits, ndcgs = [], []
    batch_size = 256
    for start in range(0, len(eval_examples), batch_size):
        batch = eval_examples[start:start + batch_size]
        hist_batch = torch.tensor([h for h, _ in batch], dtype=torch.long, device=device)
        targets = [t for _, t in batch]

        logits = model.score_all_items(hist_batch)  # (B, num_items)
        logits[:, PAD_ID] = float("-inf")
        logits[:, UNK_ID] = float("-inf")

        for i, target in enumerate(targets):
            negs = rng.choice(all_item_ids, size=num_negatives, replace=False)
            negs = negs[negs != target]
            candidates = np.concatenate([[target], negs])
            cand_logits = logits[i, candidates].cpu().numpy()
            rank = (cand_logits > cand_logits[0]).sum()  # 0 = top rank
            hits.append(1.0 if rank < k else 0.0)
            ndcgs.append(1.0 / np.log2(rank + 2) if rank < k else 0.0)

    return {
        "n": len(eval_examples),
        "recall_at_k": float(np.mean(hits)),
        "ndcg_at_k": float(np.mean(ndcgs)),
        "k": k,
        "num_negatives": num_negatives,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="processed data dir, e.g. data/processed/movielens")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="auto", help="'auto', 'cuda:0', 'cuda:1', or 'cpu'")
    parser.add_argument("--maxlen", type=int, default=50)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--eval-sample-users", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--unk-target-prob", type=float, default=0.01,
        help="prob. a training target is replaced with UNK_ID, so UNK's embedding "
             "gets real gradient signal in its scoring/output role. DO NOT use this "
             "generic default as-is for a real run -- set it to roughly match THIS "
             "dataset's actual item zero_shot fraction (from calib.parquet, never "
             "test, to avoid tuning on test data), e.g. ~0.004 for MovieLens, ~0.028 "
             "for Amazon Video_Games. A too-high rate over-trains UNK to look "
             "artificially common, which steals softmax probability mass from every "
             "real item and distorts coverage/set-size broadly, not just on "
             "zero_shot rows -- confirmed empirically: 0.1 inflated MovieLens's "
             "average set size ~2.4x and inverted the cold/warm coverage ordering.",
    )
    parser.add_argument(
        "--unk-history-prob", type=float, default=0.003,
        help="per-position prob. a real history item is replaced with UNK_ID. Same "
             "calibration caveat as --unk-target-prob -- keep this roughly 3-4x "
             "smaller (e.g. ~0.001 MovieLens, ~0.008 Amazon), since it compounds "
             "over up to maxlen positions per sequence.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.data_dir}/train.parquet ...")
    train_df = pd.read_parquet(Path(args.data_dir) / "train.parquet")
    print(f"  {len(train_df):,} interactions, {train_df['user_id'].nunique():,} users, "
          f"{train_df['item_id'].nunique():,} items")

    vocab = ItemVocab.build(train_df)
    print(f"  vocab size (incl. PAD/UNK): {vocab.num_items:,}")

    sequences = build_user_sequences(train_df, vocab)

    train_ds = SASRecTrainDataset(
        sequences, vocab, maxlen=args.maxlen, seed=args.seed, exclude_last=True,
        unk_target_prob=args.unk_target_prob, unk_history_prob=args.unk_history_prob,
    )
    eval_examples = build_leave_last_out_eval_set(
        sequences, vocab, maxlen=args.maxlen,
        sample_users=args.eval_sample_users, seed=args.seed,
    )
    print(f"  train examples: {len(train_ds):,}  |  sanity-eval users: {len(eval_examples):,}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True,
    )

    model = SASRec(
        num_items=vocab.num_items, maxlen=args.maxlen, d_model=args.d_model,
        num_blocks=args.num_blocks, num_heads=args.num_heads, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\nTraining on {device} for {args.epochs} epochs...")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        total_loss, n_batches = 0.0, 0
        for hist, pos, neg in train_loader:
            hist, pos, neg = hist.to(device), pos.to(device), neg.to(device)
            pos_logits, neg_logits = model(hist, pos, neg)
            # BPR-style loss (as in the original SASRec paper)
            loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        eval_metrics = sanity_eval(model, eval_examples, device, vocab.num_items)
        print(
            f"epoch {epoch}/{args.epochs}  loss={avg_loss:.4f}  "
            f"recall@{eval_metrics.get('k')}={eval_metrics['recall_at_k']}  "
            f"ndcg@{eval_metrics.get('k')}={eval_metrics['ndcg_at_k']}  "
            f"({elapsed:.1f}s)"
        )
        history.append({"epoch": epoch, "loss": avg_loss, **eval_metrics})

    config = vars(args) | {"num_items": vocab.num_items}
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    with open(out_dir / "train_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nSaved model, vocab, config, and training history to {out_dir}/")


if __name__ == "__main__":
    main()