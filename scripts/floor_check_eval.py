"""
Floor-bound check (coldstart.floor_check) on a trained checkpoint, for
the item cold bucket: is the cold set size close to the floor forced by
how little the model discriminates among cold items, or is there signal
that the Mondrian/window calibration does not use?

Reuses the SAME validation-slice selection procedure as
scripts/evaluate_final.py (calibrate on the first 80% of the
calibration window, select on the last 20%) so the M6 window used here
matches the paper's headline number exactly.

Run once per checkpoint:

    python scripts/floor_check_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/floor_check_seed0.json --device auto

    python scripts/floor_check_eval.py \
        --data-dir data/processed/amazon_video_games \
        --checkpoint-dir checkpoints/amazon_video_games \
        --out results/amazon_video_games/floor_check_seed0.json --device auto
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_final as ef  # noqa: E402  (M6 chosen by the paper's own code)
from coldstart.conformal import _masked_softmax  # noqa: E402
from coldstart.floor_check import floor_check  # noqa: E402
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import SASRec, UNK_ID  # noqa: E402
from coldstart.set_size import batched_aps_exact, bucket_index_right_closed, coldness_snapshots  # noqa: E402


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        if not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU.")
            return torch.device("cpu")
        n = torch.cuda.device_count()
        chosen = "cuda:1" if n > 1 else "cuda:0"
        print(f"Auto-selected device {chosen} ({n} GPU(s) visible).")
        return torch.device(chosen)
    return torch.device(requested)


def calib_edges(calib_coldness: np.ndarray, n_buckets: int = 3) -> np.ndarray:
    nz = calib_coldness[calib_coldness > 0]
    edges = np.quantile(nz, np.linspace(0, 1, n_buckets + 1))
    edges[0] = 0
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) != n_buckets + 1:
        raise ValueError(f"degenerate coldness edges: {edges}")
    return edges


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--window-grid", type=float, nargs="+",
                        default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--floor-check-batch-size", type=int, default=128)
    parser.add_argument("--sample-n", type=int, default=20_000,
                        help="how many real cold-labeled test instances to run the floor check on")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    t_start = time.time()
    device = pick_device(args.device)
    data_dir, ckpt_dir = Path(args.data_dir), Path(args.checkpoint_dir)

    print("Loading data and checkpoint...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    with open(ckpt_dir / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    with open(ckpt_dir / "config.json") as f:
        cfg = json.load(f)
    V = cfg["num_items"]
    model = SASRec(num_items=V, maxlen=cfg["maxlen"], d_model=cfg["d_model"], num_blocks=cfg["num_blocks"],
                   num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    model.eval()

    print("Building calib/test instances...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    item_edges = calib_edges(calib.item_coldness)
    print(f"  item edges: {item_edges[1:-1]}")

    c_unk = calib.target_idx.numpy() == UNK_ID
    c_real = ~c_unk
    t_unk = test.target_idx.numpy() == UNK_ID
    t_real = ~t_unk
    c_ib = calib.item_coldness_bucket
    t_ib = test.item_coldness_bucket

    print("Scoring calibration set (exact APS) and selecting M6's window with evaluate_final.py's own code...")
    t0 = time.time()
    cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    c_ts = calib.timestamp.astype(np.float64)
    selected_window, selection, q6, kept = ef.select_m6_window(cs, c_real, c_ib, c_ts, args.window_grid,
                                                               args.alpha, args.min_effective_n)
    print(f"  selected window omega = {selected_window}")
    q_hat_cold = q6["cold"]
    n_kept_cold = kept["cold"]
    print(f"  q_hat_cold = {q_hat_cold:.4f}  (calibrated on the most recent {n_kept_cold:,} cold-bucket examples)")
    print(f"  ({time.time() - t0:.1f}s)")

    print("Selecting real cold-labeled test instances and their timestamps...")
    cold_real_mask = t_real & (t_ib == "cold")
    idx_cold = np.where(cold_real_mask)[0]
    rng = np.random.default_rng(args.seed)
    sample = idx_cold if len(idx_cold) <= args.sample_n else rng.choice(idx_cold, size=args.sample_n, replace=False)
    print(f"  {len(idx_cold):,} real cold-labeled test instances total; running the floor check on {len(sample):,}")

    print("Building per-candidate coldness -> bucket snapshots for the sample...")
    t0 = time.time()
    all_df = pd.concat([train_df[["item_id", "timestamp"]], calib_df[["item_id", "timestamp"]],
                        test_df[["item_id", "timestamp"]]], ignore_index=True)
    lookup = pd.Index(list(vocab.item_to_idx.keys()))
    pos = lookup.get_indexer(all_df["item_id"].to_numpy())
    vidx = np.where(pos >= 0, np.asarray(list(vocab.item_to_idx.values()))[np.maximum(pos, 0)], UNK_ID)
    ev_order = np.argsort(all_df["timestamp"].to_numpy(), kind="mergesort")
    ev_ts = all_df["timestamp"].to_numpy()[ev_order]
    ev_item = vidx[ev_order].astype(np.int64)
    del all_df

    item_inner = torch.tensor(item_edges[1:-1], dtype=torch.float64, device=device)
    bucket_of_candidate = torch.zeros((len(sample), V), dtype=torch.bool)
    for positions, counts in coldness_snapshots(ev_ts, ev_item, test.timestamp[sample], V,
                                                chunk_size=args.floor_check_batch_size):
        counts_f = torch.from_numpy(counts).to(device).double()
        b_idx = bucket_index_right_closed(counts_f, item_inner)  # 0=cold,1=medium,2=warm
        bucket_of_candidate[positions] = (b_idx == 0).cpu()
    print(f"  ({time.time() - t0:.1f}s)")

    print("Running the floor check...")
    t0 = time.time()
    result = floor_check(
        model, test.hist_matrix[sample], test.target_idx[sample], bucket_of_candidate,
        q_hat_cold, args.alpha, device, batch_size=args.floor_check_batch_size,
        mask_fn=_masked_softmax,
    )
    print(f"  ({time.time() - t0:.1f}s)")

    out = {
        "alpha": args.alpha,
        "selected_window": selected_window,
        "window_selection": selection,
        "q_hat_cold": q_hat_cold,
        "n_kept_cold_calib": n_kept_cold,
        "n_instances": result.n_instances,
        "mean_n_cold_candidates": result.mean_n_bucket,
        "theoretical_floor_size": result.floor_size,
        "observed_cold_set_size": result.observed_bucket_set_size,
        "floor_ratio": result.observed_bucket_set_size / result.floor_size if result.floor_size > 0 else None,
        "rank_ks_statistic": result.ks_statistic,
        "rank_ks_pvalue": result.ks_pvalue,
        "rank_mean": float(result.ranks.mean()),
        "rank_median": float(np.median(result.ranks)),
        "runtime_seconds": time.time() - t_start,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== FLOOR CHECK RESULTS ===")
    print(json.dumps(out, indent=2))
    print(f"\nInterpretation: observed/floor = {out['floor_ratio']:.3f}  "
          f"(1.0 = exactly at the forced floor; well below 1.0 = the model has real, "
          f"unused signal among cold items; KS statistic {result.ks_statistic:.4f} -- "
          f"larger means the true item's rank is LESS uniform, i.e. more real signal)")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
