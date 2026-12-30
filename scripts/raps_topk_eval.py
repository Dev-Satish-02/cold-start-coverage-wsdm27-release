"""
RAPS and fixed-length lists: can a set-size-reducing score lower the
price of coverage, and how often does a top-K list reach cold items?

  1. RAPS vs APS for M1 (standard) and M6 (the paper's method): coverage
     by item bucket and EXACT set sizes. RAPS's k_reg is the (1 - alpha)
     quantile of true-item ranks and lambda is chosen to minimize M1's
     exact set size, both on the calibration-window validation slice,
     never on test.
  2. Fixed top-K lists (no calibration at all), K in {10, 100, 1000,
     10000}: how often the true item is in the list, per item bucket, and
     the list length needed to cover 90% of each bucket's true items.

M6's window and its minimum-effective-n floor are chosen exactly as in
scripts/evaluate_final.py (functions imported from it).

Run once per checkpoint:

    python scripts/raps_topk_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/raps_topk_seed0.json --device auto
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_final as ef  # noqa: E402
from coldstart.conformal import _masked_softmax, calibrate_threshold  # noqa: E402
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import PAD_ID, SASRec, UNK_ID  # noqa: E402
from coldstart.raps import batched_score_and_rank_stats, group_end_positions, raps_from_stats  # noqa: E402
from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)

BUCKETS = ["cold", "medium", "warm"]


def coverage_block(covered, real, unk, item_b, alpha):
    by = ef._by_bucket(covered[real], item_b[real], BUCKETS)
    return {"real_marginal": float(covered[real].mean()), "by_item_bucket": by,
            "worst_item_bucket_gap": (1 - alpha) - min(v["coverage"] for v in by.values()),
            "unk_marginal": float(covered[unk].mean()) if unk.any() else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--lambda-grid", type=float, nargs="+", default=[0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    parser.add_argument("--window-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--top-k", type=int, nargs="+", default=[10, 100, 1000, 10000])
    parser.add_argument("--val-size-sample", type=int, default=5000)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sample-seed", type=int, default=0)
    args = parser.parse_args()
    alpha = args.alpha

    t_start = time.time()
    device = ef.pick_device(args.device)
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

    print("Building instances and one scoring pass (exact APS, tie-group rank m, list rank r)...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    item_edges = ef.calib_edges(calib.item_coldness)
    for name, inst in (("calib", calib), ("test", test)):
        ef.check_stored_labels(f"{name} item", inst.item_coldness, inst.item_coldness_bucket, item_edges)
    c_aps, c_m, c_r = batched_score_and_rank_stats(model, calib.hist_matrix, calib.target_idx, device,
                                                   args.score_batch_size, _masked_softmax)
    t_aps, t_m, t_r = batched_score_and_rank_stats(model, test.hist_matrix, test.target_idx, device,
                                                   args.score_batch_size, _masked_softmax)

    c_real = calib.target_idx.numpy() != UNK_ID
    t_real = test.target_idx.numpy() != UNK_ID
    t_unk = ~t_real
    c_ib, t_ib = calib.item_coldness_bucket, test.item_coldness_bucket
    c_ts = calib.timestamp.astype(np.float64)
    cut = np.quantile(c_ts, 0.8)
    fit_all, val_all = c_ts < cut, c_ts >= cut

    # ---------------- RAPS hyperparameters, on the validation slice only
    k_reg = int(np.ceil(np.quantile(c_r[fit_all], 1 - alpha)))
    print(f"  k_reg = {k_reg} (the {1 - alpha:.0%} quantile of true-item ranks on the fit slice)")
    rng = np.random.default_rng(args.sample_seed)
    val_idx = np.where(val_all)[0]
    val_idx = rng.choice(val_idx, size=min(args.val_size_sample, len(val_idx)), replace=False)
    q_by_lam = {lam: calibrate_threshold(raps_from_stats(c_aps[fit_all], c_m[fit_all], lam, k_reg), alpha)
                for lam in args.lambda_grid}
    size_by_lam = {lam: 0.0 for lam in args.lambda_grid}
    with torch.no_grad():
        for start in range(0, len(val_idx), args.batch_size):
            rows = val_idx[start:start + args.batch_size]
            probs = _masked_softmax(model.score_all_items(calib.hist_matrix[rows].to(device)))
            s_sorted, order = aps_scores_all_candidates(probs)
            pen = torch.clamp(group_end_positions(torch.gather(probs.double(), 1, order)) - k_reg, min=0)
            for lam in args.lambda_grid:
                thr = torch.full_like(s_sorted, q_by_lam[lam])
                thr[:, PAD_ID] = float("-inf")
                size_by_lam[lam] += float(set_sizes(s_sorted + lam * pen, order, thr).sum())
    size_by_lam = {lam: v / len(val_idx) for lam, v in size_by_lam.items()}
    lam_star = min(sorted(args.lambda_grid), key=lambda lam: size_by_lam[lam])  # ties -> smaller lambda
    print(f"  validation mean M1 set size by lambda: { {k: round(v, 1) for k, v in size_by_lam.items()} } "
          f"-> lambda = {lam_star}")

    # ---------------- M1 and M6 under both scores
    n_calib_b = {b: int((c_real & (c_ib == b)).sum()) for b in BUCKETS}
    eligible = [w for w in args.window_grid
                if min(max(1, int(np.ceil(w * n_calib_b[b]))) for b in BUCKETS) >= args.min_effective_n]
    fit_mask, val_mask = c_real & fit_all, c_real & val_all
    variants, results = {}, {}
    for score_name, lam in (("APS", 0.0), ("RAPS", lam_star)):
        cs = raps_from_stats(c_aps, c_m, lam, k_reg)
        tsc = raps_from_stats(t_aps, t_m, lam, k_reg)
        q_unk = calibrate_threshold(cs[~c_real], alpha)
        q1 = calibrate_threshold(cs, alpha)
        fit = {"s": cs[fit_mask], "b": c_ib[fit_mask], "t": c_ts[fit_mask]}
        val = {"s": cs[val_mask], "b": c_ib[val_mask]}
        sel = ef.select_param(ef.cal_m6, args.window_grid, fit, val, alpha, eligible)
        q6 = ef.cal_m6(cs[c_real], c_ib[c_real], c_ts[c_real], sel["selected"], alpha)
        thr1 = np.full(len(test), q1)
        thr6 = np.where(t_real, pd.Series(t_ib).map(q6).to_numpy(dtype=np.float64), q_unk)
        variants[f"M1_{score_name}"] = {"lam": lam, "vec": [q1, q1, q1], "unk": q1, "covered": tsc <= thr1}
        variants[f"M6_{score_name}"] = {"lam": lam, "vec": [q6[b] for b in BUCKETS], "unk": q_unk,
                                        "covered": tsc <= thr6, "window": sel["selected"]}

    print("Exact per-candidate set sizes on a fixed test sample...")
    t0 = time.time()
    sample = np.random.default_rng(args.sample_seed).choice(len(test), size=min(args.set_size_sample, len(test)),
                                                            replace=False)
    all_df = pd.concat([train_df[["item_id", "timestamp"]], calib_df[["item_id", "timestamp"]],
                        test_df[["item_id", "timestamp"]]], ignore_index=True)
    lookup = pd.Index(list(vocab.item_to_idx.keys()))
    pos = lookup.get_indexer(all_df["item_id"].to_numpy())
    vidx = np.where(pos >= 0, np.asarray(list(vocab.item_to_idx.values()))[np.maximum(pos, 0)], UNK_ID)
    ev_order = np.argsort(all_df["timestamp"].to_numpy(), kind="mergesort")
    ev_ts, ev_item = all_df["timestamp"].to_numpy()[ev_order], vidx[ev_order].astype(np.int64)
    del all_df
    item_inner = torch.tensor(item_edges[1:-1], dtype=torch.float64, device=device)
    sizes = {k: np.empty(len(sample), dtype=np.int64) for k in variants}
    agree = {k: 0 for k in variants}
    with torch.no_grad():
        for positions, counts in coldness_snapshots(ev_ts, ev_item, test.timestamp[sample], V,
                                                    chunk_size=args.batch_size):
            rows = sample[positions]
            probs = _masked_softmax(model.score_all_items(test.hist_matrix[rows].to(device)))
            s_sorted, order = aps_scores_all_candidates(probs)
            pen = torch.clamp(group_end_positions(torch.gather(probs.double(), 1, order)) - k_reg, min=0)
            b_idx = bucket_index_right_closed(torch.from_numpy(counts).to(device).double(), item_inner)
            true_idx = test.target_idx[rows].to(device).unsqueeze(1)
            for name, v in variants.items():
                s_v = s_sorted + v["lam"] * pen if v["lam"] else s_sorted
                vec = torch.tensor(v["vec"], dtype=torch.float64, device=device).expand(len(rows), 3)
                thr = vec.gather(1, b_idx)
                thr[:, UNK_ID] = v["unk"]
                thr[:, PAD_ID] = float("-inf")
                sizes[name][positions] = set_sizes(s_v, order, thr).cpu().numpy()
                s_item = scores_in_item_order(s_v, order)
                in_set = (s_item.gather(1, true_idx) <= thr.gather(1, true_idx)).squeeze(1).cpu().numpy()
                agree[name] += int((in_set == v["covered"][rows]).sum())
    print(f"  ({time.time() - t0:.1f}s)")
    for name, v in variants.items():
        z = sizes[name]
        results[name] = {"coverage": coverage_block(v["covered"], t_real, t_unk, t_ib, alpha),
                         "set_size": {"mean": float(z.mean()), "median": float(np.median(z)),
                                      "mean_frac_of_candidates": float(z.mean()) / (V - 1)},
                         "label_inclusion_agreement": agree[name] / len(sample)}
        if "window" in v:
            results[name]["window"] = v["window"]

    # ---------------- fixed top-K lists (no calibration)
    top_k = {}
    for K in args.top_k:
        if K >= V - 1:
            continue
        hit = t_r <= K
        top_k[str(K)] = {"frac_of_catalog": K / (V - 1),
                         "by_item_bucket": {b: float(hit[t_real & (t_ib == b)].mean()) for b in BUCKETS},
                         "real_marginal": float(hit[t_real].mean())}
    needed = {b: int(np.quantile(t_r[t_real & (t_ib == b)], 1 - alpha, method="higher")) for b in BUCKETS}
    needed_frac = {b: needed[b] / (V - 1) for b in BUCKETS}

    out = {"alpha": alpha, "k_reg": k_reg, "lambda_star": lam_star, "val_mean_set_size_by_lambda": size_by_lam,
           "variants": results, "top_k": top_k, "list_length_for_target_coverage": needed,
           "list_length_for_target_coverage_frac": needed_frac, "n_candidates": V - 1,
           "runtime_seconds": time.time() - t_start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== APS vs RAPS (alpha={alpha}, real-item labels; lambda*={lam_star}, k_reg={k_reg}) ===")
    print(f"{'variant':10s} {'marginal':>9s} {'cold':>7s} {'warm':>7s} {'gap':>7s} {'%cat':>7s} {'agree':>7s}")
    for name, r in results.items():
        c = r["coverage"]
        print(f"{name:10s} {c['real_marginal']:9.3f} {c['by_item_bucket']['cold']['coverage']:7.3f} "
              f"{c['by_item_bucket']['warm']['coverage']:7.3f} {c['worst_item_bucket_gap']:7.3f} "
              f"{100 * r['set_size']['mean_frac_of_candidates']:6.1f}% {r['label_inclusion_agreement']:7.4f}")
    print("=== fixed top-K lists: share of true items inside the list ===")
    for K, v in top_k.items():
        print(f"  K={K:>6s} ({100 * v['frac_of_catalog']:5.2f}% of catalog)  " +
              "  ".join(f"{b}={v['by_item_bucket'][b]:.3f}" for b in BUCKETS))
    print("  list length needed for 90% coverage: " +
          "  ".join(f"{b}={needed[b]:,} ({100 * needed_frac[b]:.1f}%)" for b in BUCKETS))
    print(f"\nSaved to {args.out}  ({out['runtime_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
