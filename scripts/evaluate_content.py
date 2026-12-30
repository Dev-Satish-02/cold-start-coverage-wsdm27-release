"""
Evaluate the content-aware model with the same methods.

What changes relative to the ID model's evaluation:

  * No UNK. Every true label is a specific item with its own score, so
    ZERO-SHOT items (no interaction before t) form a real fourth item
    bucket, calibrated and evaluated like cold/medium/warm. Covering one
    now means naming that item, not "some new item".

  * Candidate universe (--availability, default "all"): every item in the
    dataset is a candidate at every instance -- the standard full-catalog
    protocol for cold-start evaluation. At any time t the zero-interaction
    pool therefore holds thousands of items (future releases and items
    appearing right now), and a new true item can only be found through
    its content. The alternative, "first_seen" (an item becomes
    available at its first interaction), is offered only as a flagged
    sensitivity check: under it, a zero-shot target is typically the
    ONLY available item with zero interactions, so per-bucket
    calibration could cover zero-shot items through the catalog's
    structure instead of the model. "all" can only make the task harder.

Everything else follows scripts/evaluate_final.py: exact APS, M1 / M2
(item buckets) / M6 (recent window chosen on the calibration-window
validation slice with the 1,000-example floor -- now over four buckets),
exact per-candidate set sizes, and the label-inclusion consistency check.
Added: the floor analysis (scripts/floor_check_eval.py) for the cold and
zero-shot buckets, and fixed top-K list coverage.

    python scripts/evaluate_content.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens_content_seed0 \
        --out results/movielens/content_seed0.json --device auto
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_final as ef  # noqa: E402
from bucket_sensitivity_eval import select_window  # noqa: E402  (M6 selection generalized to any buckets)
from coldstart.conformal import calibrate_threshold  # noqa: E402
from coldstart.content.catalog import ItemCatalog  # noqa: E402
from coldstart.content.content_data import availability_mask, batched_available_stats, masked_probs  # noqa: E402
from coldstart.content.content_sasrec import ContentSASRec  # noqa: E402
from coldstart.floor_check import uniform_ks_test  # noqa: E402
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import PAD_ID  # noqa: E402
from coldstart.mondrian import mondrian_calibrate  # noqa: E402
from coldstart.mondrian_recency import mondrian_recent_window_calibrate  # noqa: E402
from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)

B4 = ["zero_shot", "cold", "medium", "warm"]


def load_model(ckpt: Path, device):
    cfg = json.loads((ckpt / "config.json").read_text())
    catalog = ItemCatalog.from_frame(pd.read_parquet(cfg["content"]))
    emb = np.load(cfg["emb"])
    model = ContentSASRec(torch.from_numpy(emb.copy()), torch.from_numpy(catalog.in_train.copy()), maxlen=cfg["maxlen"],
                          d_model=cfg["d_model"], num_blocks=cfg["num_blocks"], num_heads=cfg["num_heads"],
                          dropout=cfg["dropout"], id_dropout=cfg["id_dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt / "model.pt", map_location=device))
    return model.eval(), catalog, cfg


def report(covered, item_b, user_b, alpha, n_real):
    by = ef._by_bucket(covered, item_b, B4)
    warm_side = {k: v for k, v in by.items() if k != "zero_shot"}
    return {"marginal": float(covered.mean()), "by_item_bucket": by,
            "by_user_bucket": ef._by_bucket(covered, user_b, ef.USER_BUCKETS),
            "worst_gap_all_buckets": (1 - alpha) - min(v["coverage"] for v in by.values()),
            "worst_gap_cold_medium_warm": (1 - alpha) - min(v["coverage"] for v in warm_side.values()),
            "n": n_real}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--availability", choices=["all", "first_seen"], default="all")
    parser.add_argument("--window-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--top-k", type=int, nargs="+", default=[10, 100, 1000, 10000])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--floor-sample", type=int, default=20_000)
    parser.add_argument("--set-size-batch-size", type=int, default=128)
    parser.add_argument("--sample-seed", type=int, default=0)
    args = parser.parse_args()
    alpha = args.alpha
    if args.availability == "first_seen":
        print("WARNING: --availability first_seen can identify zero-shot targets through the catalog's "
              "structure; use it only as a sensitivity check, never for headline results.")

    t_start = time.time()
    device = ef.pick_device(args.device)
    data_dir = Path(args.data_dir)
    model, catalog, cfg = load_model(Path(args.checkpoint_dir), device)
    N = catalog.n_items
    first_ts = catalog.first_ts.copy() if args.availability == "first_seen" else np.full(N, -np.inf)
    first_ts[PAD_ID] = np.inf

    print("Loading data and building instances (catalog indices, no UNK)...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, catalog, maxlen=cfg["maxlen"])
    item_edges = ef.calib_edges(calib.item_coldness)
    for name, inst in (("calib", calib), ("test", test)):
        ef.check_stored_labels(f"{name} item", inst.item_coldness, inst.item_coldness_bucket, item_edges)
    c_ib, t_ib = calib.item_coldness_bucket, test.item_coldness_bucket
    c_ts = calib.timestamp.astype(np.float64)
    print(f"  calib {len(calib):,}, test {len(test):,}; test zero-shot share {np.mean(t_ib == 'zero_shot'):.1%}")

    print("Scoring every instance against the full catalog (exact APS, list rank)...")
    t0 = time.time()
    cs, c_r, _ = batched_available_stats(model, calib.hist_matrix, calib.target_idx, c_ts, first_ts, device,
                                         args.score_batch_size)
    tsc, t_r, t_navail = batched_available_stats(model, test.hist_matrix, test.target_idx,
                                                 test.timestamp.astype(np.float64), first_ts, device,
                                                 args.score_batch_size)
    print(f"  ({time.time() - t0:.0f}s)")

    # ---------------- calibration: M1, M2 (4 item buckets), M6 (window with the floor, 4 buckets)
    all_real = np.ones(len(calib), dtype=bool)
    q1 = calibrate_threshold(cs, alpha)
    q2 = {k: v["q_hat"] for k, v in mondrian_calibrate(cs, c_ib, alpha).items()}
    window = select_window(cs, c_ib, c_ts, all_real, np.quantile(c_ts, 0.8), alpha, args.window_grid, B4,
                           args.min_effective_n)
    q6 = {k: v["q_hat"] for k, v in mondrian_recent_window_calibrate(cs, c_ib, c_ts, window, alpha).items()}
    methods = {"M1_standard": {b: q1 for b in B4}, "M2_mondrian_item": q2, "M6_mondrian_window": q6}
    print(f"  M6 window = {window}; thresholds " + ", ".join(f"{b} {q6.get(b, np.inf):.4f}" for b in B4))

    results = {}
    for name, q in methods.items():
        thr = pd.Series(t_ib).map(q).fillna(np.inf).to_numpy(dtype=np.float64)
        cov = tsc <= thr
        results[name] = {"thresholds": {b: float(q.get(b, np.inf)) for b in B4},
                         "coverage": report(cov, t_ib, test.user_coldness_bucket, alpha, len(test)),
                         "_covered": cov}

    # ---------------- exact set sizes, floor checks
    print("Exact per-candidate set sizes and floor checks...")
    t0 = time.time()
    rng = np.random.default_rng(args.sample_seed)
    size_rows = rng.choice(len(test), size=min(args.set_size_sample, len(test)), replace=False)
    floor_rows = {}
    for b in ("zero_shot", "cold"):
        idx = np.where(t_ib == b)[0]
        floor_rows[b] = idx if len(idx) <= args.floor_sample else rng.choice(idx, size=args.floor_sample, replace=False)
    all_rows = np.unique(np.concatenate([size_rows, *floor_rows.values()]))
    in_size = np.isin(all_rows, size_rows)
    in_floor = {b: np.isin(all_rows, r) for b, r in floor_rows.items()}

    all_df = pd.concat([train_df[["item_id", "timestamp"]], calib_df[["item_id", "timestamp"]],
                        test_df[["item_id", "timestamp"]]], ignore_index=True)
    ev_item = np.array([catalog.encode(i) for i in all_df["item_id"].to_numpy()], dtype=np.int64)
    ev_order = np.argsort(all_df["timestamp"].to_numpy(), kind="mergesort")
    ev_ts, ev_item = all_df["timestamp"].to_numpy()[ev_order], ev_item[ev_order]
    del all_df
    item_inner = torch.tensor(item_edges[1:-1], dtype=torch.float64, device=device)
    first_ts_t = torch.as_tensor(first_ts, dtype=torch.float64, device=device)
    q_vec = {name: torch.tensor([results[name]["thresholds"][b] for b in B4], dtype=torch.float64, device=device)
             for name in methods}

    sizes = {name: [] for name in methods}
    size_frac = {name: [] for name in methods}
    agree = {name: 0 for name in methods}
    floor_acc = {b: {"n_bucket": [], "included": [], "rank": []} for b in floor_rows}
    b_col = {b: j for j, b in enumerate(B4)}
    with torch.no_grad():
        for positions, counts in coldness_snapshots(ev_ts, ev_item, test.timestamp[all_rows], N,
                                                    chunk_size=args.set_size_batch_size):
            rows = all_rows[positions]
            ts = torch.as_tensor(test.timestamp[rows].astype(np.float64), device=device)
            avail = availability_mask(ts, first_ts_t)
            probs = masked_probs(model.score_all_items(test.hist_matrix[rows].to(device)), avail)
            s_sorted, order = aps_scores_all_candidates(probs)
            s_item = scores_in_item_order(s_sorted, order)
            cnt = torch.from_numpy(counts).to(device).double()
            b4 = torch.where(cnt == 0, torch.zeros_like(cnt, dtype=torch.long), 1 + bucket_index_right_closed(cnt, item_inner))
            true_idx = test.target_idx[rows].to(device).unsqueeze(1)
            n_av = avail.sum(1).double()
            sel = torch.from_numpy(in_size[positions]).to(device)
            for name in methods:
                thr = q_vec[name][b4].masked_fill(~avail, float("-inf"))
                z = set_sizes(s_sorted, order, thr)
                if sel.any():
                    sizes[name].append(z[sel].cpu().numpy())
                    size_frac[name].append((z[sel] / n_av[sel]).cpu().numpy())
                    in_set = (s_item.gather(1, true_idx) <= thr.gather(1, true_idx)).squeeze(1)[sel].cpu().numpy()
                    agree[name] += int((in_set == results[name]["_covered"][rows[sel.cpu().numpy()]]).sum())
            p_true = probs.gather(1, true_idx)
            for b, flag in in_floor.items():
                fsel = torch.from_numpy(flag[positions]).to(device)
                if not fsel.any():
                    continue
                mask = (b4 == b_col[b]) & avail
                incl = (s_item <= q_vec["M6_mondrian_window"][b_col[b]]) & mask
                floor_acc[b]["n_bucket"].append(mask.sum(1)[fsel].cpu().numpy())
                floor_acc[b]["included"].append(incl.sum(1)[fsel].cpu().numpy())
                floor_acc[b]["rank"].append(((probs > p_true) & mask).sum(1)[fsel].cpu().numpy())
    print(f"  ({time.time() - t0:.0f}s)")

    for name in methods:
        z, zf = np.concatenate(sizes[name]), np.concatenate(size_frac[name])
        results[name]["set_size"] = {"mean": float(z.mean()), "median": float(np.median(z)),
                                     "mean_frac_of_catalog": float(zf.mean())}
        results[name]["label_inclusion_agreement"] = agree[name] / len(size_rows)
        del results[name]["_covered"]

    floor = {}
    for b, acc in floor_acc.items():
        nb = np.concatenate(acc["n_bucket"]).astype(np.float64)
        inc = np.concatenate(acc["included"]).astype(np.float64)
        rk = np.concatenate(acc["rank"]).astype(np.float64)
        ks, p = uniform_ks_test(rk, nb)
        floor[b] = {"n_instances": int(len(nb)), "mean_n_bucket": float(nb.mean()),
                    "floor_size": float((1 - alpha) * nb.mean()), "observed_bucket_set_size": float(inc.mean()),
                    "floor_ratio": float(inc.mean() / ((1 - alpha) * nb.mean())), "rank_ks_statistic": ks,
                    "rank_ks_pvalue": p, "rank_median": float(np.median(rk)),
                    "rank_median_frac": float(np.median(rk / np.maximum(nb, 1)))}

    top_k = {str(K): {b: float((t_r[t_ib == b] <= K).mean()) for b in B4 if (t_ib == b).any()}
             for K in args.top_k if K < N - 1}
    needed = {b: int(np.quantile(t_r[t_ib == b], 1 - alpha, method="higher")) for b in B4 if (t_ib == b).any()}

    out = {"model": "ContentSASRec", "checkpoint": str(args.checkpoint_dir), "seed": cfg["seed"],
           "encoder": cfg.get("encoder"), "availability": args.availability, "alpha": alpha,
           "n_catalog": N - 1, "mean_available": float(t_navail.mean()), "m6_window": window,
           "item_bucket_edges": [float(e) for e in item_edges], "methods": results, "floor_check": floor,
           "top_k": top_k, "list_length_for_target_coverage": needed,
           "list_length_for_target_coverage_frac": {b: v / (N - 1) for b, v in needed.items()},
           "runtime_seconds": time.time() - t_start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\n=== CONTENT MODEL (alpha={alpha}, availability={args.availability}, catalog {N - 1:,}) ===")
    print(f"{'method':20s} {'marg':>6s} " + " ".join(f"{b:>9s}" for b in B4) + f" {'gap(all)':>9s} {'%cat':>6s} {'agree':>7s}")
    for name, r in results.items():
        c = r["coverage"]
        print(f"{name:20s} {c['marginal']:6.3f} " +
              " ".join(f"{c['by_item_bucket'].get(b, {'coverage': float('nan')})['coverage']:9.3f}" for b in B4) +
              f" {100 * c['worst_gap_all_buckets']:9.1f} {100 * r['set_size']['mean_frac_of_catalog']:5.1f}% "
              f"{r['label_inclusion_agreement']:7.4f}")
    for b, f in floor.items():
        print(f"floor check [{b}]: set/floor {f['floor_ratio']:.3f}  KS {f['rank_ks_statistic']:.3f}  "
              f"median rank {100 * f['rank_median_frac']:.1f}% of {f['mean_n_bucket']:,.0f} candidates")
    print("fixed-list length for 90% coverage: " + "  ".join(f"{b} {v:,}" for b, v in needed.items()))
    print(f"\nSaved to {args.out}  ({out['runtime_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
