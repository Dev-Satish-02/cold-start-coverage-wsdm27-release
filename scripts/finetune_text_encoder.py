"""
Fine-tune the text encoder on this dataset's training window, then save it
for scripts/embed_item_content.py.

Reports retrieval accuracy on held-out validation pairs (the last 5% of the
training window) before and after fine-tuning, so the change is visible.

    python scripts/finetune_text_encoder.py \
        --data-dir data/processed/amazon_video_games \
        --base-encoder BAAI/bge-small-en-v1.5 \
        --out-dir checkpoints/encoders/amazon_video_games_bge_small_ft --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from coldstart.content.catalog import ItemCatalog  # noqa: E402
from coldstart.content.finetune import (  # noqa: E402
    build_contrastive_pairs,
    info_nce_loss,
    retrieval_accuracy,
    st_forward,
)


def pick_device(requested: str) -> str:
    if requested == "auto":
        if not torch.cuda.is_available():
            return "cpu"
        return "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    return requested


@torch.no_grad()
def evaluate(model, pairs, device, batch_size):
    model.eval()
    q, p = [], []
    for s in range(0, len(pairs), batch_size):
        chunk = pairs[s:s + batch_size]
        q.append(st_forward(model, [x[0] for x in chunk], device))
        p.append(st_forward(model, [x[1] for x in chunk], device))
    ids = torch.tensor([x[2] for x in pairs], device=device)
    return retrieval_accuracy(torch.cat(q), torch.cat(p), ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--content", default=None, help="item_content.parquet (default: <data-dir>/item_content.parquet)")
    parser.add_argument("--base-encoder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-pairs", type=int, default=300_000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--k-hist", type=int, default=5, help="items of history in each query")
    parser.add_argument("--max-item-chars", type=int, default=256, help="per-item truncation inside a query")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128, help="more in-batch negatives help contrastive learning")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    data_dir = Path(args.data_dir)
    content = pd.read_parquet(Path(args.content) if args.content else data_dir / "item_content.parquet")
    catalog = ItemCatalog.from_frame(content)
    texts = {int(k): t for k, t in zip(content["catalog_idx"], content["text"]) if isinstance(t, str) and t}
    train_df = pd.read_parquet(data_dir / "train.parquet")

    print("Building contrastive pairs from the TRAINING window only...")
    train_pairs, val_pairs, info = build_contrastive_pairs(train_df, catalog, texts, k_hist=args.k_hist,
                                                           n_pairs=args.n_pairs, n_val=args.n_val,
                                                           max_item_chars=args.max_item_chars, seed=args.seed)
    n_later = int((~catalog.in_train[1:]).sum())
    print(f"  {info['n_train_pairs']:,} training pairs, {info['n_val_pairs']:,} validation pairs; "
          f"{info['n_distinct_items_seen']:,} distinct items seen, all from the training window "
          f"({n_later:,} items first seen after training are never used)")

    model = SentenceTransformer(args.base_encoder, device=device)
    model.max_seq_length = args.max_seq_length
    before = evaluate(model, val_pairs, device, 256)
    print(f"  validation retrieval BEFORE: acc@1 {before['acc@1']:.4f}, acc@10 {before['acc@10']:.4f} "
          f"(pessimistic {before['acc@10_pessimistic']:.4f}; {before['n_candidates']:,} candidates, "
          f"random guessing gives acc@10 = {min(1.0, 10 / before['n_candidates']):.4f})")

    steps_per_epoch = math.ceil(len(train_pairs) / args.batch_size)
    total = steps_per_epoch * args.epochs
    warm = max(1, int(args.warmup_frac * total))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    use_amp = str(device).startswith("cuda")
    history, step, t0 = [], 0, time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train_pairs))
        model.train()
        running = []
        for s in range(0, len(order), args.batch_size):
            batch = [train_pairs[i] for i in order[s:s + args.batch_size]]
            if len(batch) < 2:
                continue
            ids = torch.tensor([b[2] for b in batch], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                q = st_forward(model, [b[0] for b in batch], device)
                p = st_forward(model, [b[1] for b in batch], device)
                loss = info_nce_loss(q.float(), p.float(), ids, args.scale)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running.append(loss.item())
            step += 1
            if step % 200 == 0 or step == total:
                history.append({"step": step, "loss": float(np.mean(running))})
                print(f"  step {step}/{total}  loss {np.mean(running):.4f}  ({time.time() - t0:.0f}s)")
                running = []

    after = evaluate(model, val_pairs, device, 256)
    print(f"  validation retrieval AFTER:  acc@1 {after['acc@1']:.4f}, acc@10 {after['acc@10']:.4f} "
          f"(pessimistic {after['acc@10_pessimistic']:.4f})")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    meta = {"base_encoder": args.base_encoder, "pairs": info, "hyperparameters": {k: v for k, v in vars(args).items()},
            "validation_before": before, "validation_after": after, "loss_history": history,
            "seconds": time.time() - t0}
    (out / "finetune_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved the fine-tuned encoder to {out}/")


if __name__ == "__main__":
    main()
