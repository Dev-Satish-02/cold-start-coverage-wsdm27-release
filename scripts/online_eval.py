"""
Online recalibration against residual drift. Compares, on one
checkpoint and the APS score:

  static M6   -- the paper's method: thresholds fixed at the end of the
                 calibration window
  rolling M6  -- each bucket recalibrated before every test chunk on its
                 most recent labeled examples (same window size, sliding
                 forward). --lag-days sweeps a feedback-delay sensitivity
                 check: each value withholds that many days of the most recent
                 labels, continuously. 0.0 (immediate feedback) is always
                 included and reported as
                 "M6_rolling"; other values as "M6_rolling_lag{d}d". A
                 lag large enough that a chunk has NO visible labels
                 yet falls back to an infinite threshold -- trivially
                 "covering" that chunk by admitting everything, which
                 inflates naive coverage rather than reflecting genuine
                 recovery, so degenerate_frac (the share of predictions
                 this happened for) is reported for every lag and must
                 be read alongside coverage, not instead of it.
  M6 + ACI    -- per-bucket adaptive conformal inference on top of M6's
                 recent-window scores (labels arrive after each prediction)

Reports real-item coverage by
item bucket, coverage of the cold bucket within each test chunk (does
the method keep up over time?), and exact set sizes (each candidate
against its own bucket's threshold at that moment).

M6's window and the floor on it are chosen exactly as in
scripts/evaluate_final.py (functions imported from it), and ACI's step
size gamma is chosen on the same validation slice (first 80% of the
calibration window as base, last 20% as the stream), never on test.

Run once per checkpoint:

    python scripts/online_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/online_seed0.json --device auto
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

import evaluate_final as ef  # noqa: E402  (reuse the paper's exact selection/labeling code)
from coldstart.conformal import _masked_softmax, calibrate_threshold  # noqa: E402
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import PAD_ID, SASRec, UNK_ID  # noqa: E402
from coldstart.online_cp import aci_bucketed, rolling_window_thresholds  # noqa: E402
from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    batched_aps_exact,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)

BUCKETS = ["cold", "medium", "warm"]


def coverage_block(covered, real, unk, item_b, alpha):
    by = ef._by_bucket(covered[real], item_b[real], BUCKETS)
    return {
        "real_marginal": float(covered[real].mean()),
        "by_item_bucket": by,
        "worst_item_bucket_gap": (1 - alpha) - min(v["coverage"] for v in by.values()),
        "unk_marginal": float(covered[unk].mean()) if unk.any() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--window-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--gamma-grid", type=float, nargs="+", default=[0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    parser.add_argument("--gamma-tolerance", type=float, default=0.005,
                        help="choose the SMALLEST gamma whose validation max deviation is within this many "
                             "coverage units (0.005 = 0.5 points, our per-bucket binomial precision) of the best "
                             "gamma. Coverage error alone always favours the largest gamma, which makes alpha_t "
                             "volatile (thresholds jumping to +inf or -inf); this picks the mildest adequate step.")
    parser.add_argument("--n-chunks", type=int, default=10)
    parser.add_argument("--lag-days", type=float, nargs="+", default=[0.0, 1.0, 7.0, 14.0],
                        help="feedback-delay sensitivity sweep for rolling M6: each "
                             "chunk's recalibration additionally withholds this many days of the most recent "
                             "labels, continuously (not only at chunk boundaries). 0.0 is immediate "
                             "feedback and is always included.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--set-size-batch-size", type=int, default=256)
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

    print("Building calib/test instances and scoring (exact APS)...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    item_edges = ef.calib_edges(calib.item_coldness)
    for name, inst in (("calib", calib), ("test", test)):
        ef.check_stored_labels(f"{name} item", inst.item_coldness, inst.item_coldness_bucket, item_edges)
    cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    tsc = batched_aps_exact(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)

    c_real = calib.target_idx.numpy() != UNK_ID
    t_real = test.target_idx.numpy() != UNK_ID
    t_unk = ~t_real
    c_ib, t_ib = calib.item_coldness_bucket, test.item_coldness_bucket
    c_ts = calib.timestamp.astype(np.float64)
    t_ts = test.timestamp.astype(np.float64)
    q_unk = calibrate_threshold(cs[~c_real], alpha)

    print("Selecting M6's window exactly as evaluate_final.py does...")
    cut = np.quantile(c_ts, 0.8)
    fit_mask, val_mask = c_real & (c_ts < cut), c_real & (c_ts >= cut)
    fit = {"s": cs[fit_mask], "b": c_ib[fit_mask], "t": c_ts[fit_mask]}
    val = {"s": cs[val_mask], "b": c_ib[val_mask]}
    n_calib_b = {b: int((c_real & (c_ib == b)).sum()) for b in BUCKETS}
    eligible = [w for w in args.window_grid
                if min(max(1, int(np.ceil(w * n_calib_b[b]))) for b in BUCKETS) >= args.min_effective_n]
    sel = ef.select_param(ef.cal_m6, args.window_grid, fit, val, alpha, eligible)
    window = sel["selected"]
    n_keep = {b: max(1, int(np.ceil(window * n_calib_b[b]))) for b in BUCKETS}
    q6 = ef.cal_m6(cs[c_real], c_ib[c_real], c_ts[c_real], window, alpha)
    print(f"  window={window}  kept per bucket={n_keep}  static thresholds={ {b: round(q6[b], 4) for b in BUCKETS} }")

    # ---------------- static M6
    thr_static = np.where(t_real, pd.Series(t_ib).map(q6).to_numpy(dtype=np.float64), q_unk)
    cov_static = tsc <= thr_static

    # ---------------- rolling M6
    print(f"Rolling M6 over {args.n_chunks} test chunks...")
    test_order = np.argsort(t_ts, kind="mergesort")
    chunk_starts = np.quantile(t_ts, np.linspace(0, 1, args.n_chunks + 1)[:-1], method="lower")
    chunk_of = np.searchsorted(chunk_starts[1:], t_ts, side="right")
    pool_scores = np.concatenate([cs[c_real], tsc[t_real]])
    pool_b = np.concatenate([c_ib[c_real], t_ib[t_real]])
    pool_ts = np.concatenate([c_ts[c_real], t_ts[t_real]])
    col = {b: j for j, b in enumerate(BUCKETS)}
    b_col = np.array([col.get(b, -1) for b in t_ib])
    span_days = (t_ts.max() - t_ts.min()) / args.n_chunks / 86400
    print(f"  ~{span_days:.1f} days per chunk on average, for reference against the lag sweep")

    lag_days_list = sorted(set([0.0, *args.lag_days]))
    rolling_by_lag = {}
    for lag_days in lag_days_list:
        thr_lag_chunks = rolling_window_thresholds(pool_scores, pool_b, pool_ts, chunk_starts, n_keep, alpha,
                                                    BUCKETS, lag=lag_days * 86400)
        if lag_days == 0.0 and not np.allclose(thr_lag_chunks[0], [q6[b] for b in BUCKETS]):
            raise AssertionError("rolling chunk 0 at lag=0 must equal static M6 (nothing from the test period "
                                 "is revealed yet)")
        thr_lag = np.where(t_real, thr_lag_chunks[chunk_of, np.maximum(b_col, 0)], q_unk)
        degenerate = float(np.isposinf(thr_lag[t_real]).mean())
        rolling_by_lag[lag_days] = {"thr_chunks": thr_lag_chunks, "thr": thr_lag, "covered": tsc <= thr_lag,
                                    "degenerate_frac": degenerate}
        print(f"  lag={lag_days:5.1f}d: {100 * degenerate:.2f}% of real-label predictions have no data yet "
              f"(infinite threshold, trivially 'covered')" + ("  <-- DEGENERATE, not genuine recovery" if degenerate > 0.02 else ""))
    thr_roll_chunks = rolling_by_lag[0.0]["thr_chunks"]
    cov_roll = rolling_by_lag[0.0]["covered"]

    # ---------------- M6 + ACI: gamma chosen on the validation slice
    print("Selecting ACI's gamma on the calibration-window validation slice...")

    def recent_base(scores, buckets, ts, keep):
        out = {}
        for b in BUCKETS:
            m = buckets == b
            order = np.argsort(ts[m], kind="mergesort")
            out[b] = scores[m][order][-keep[b]:]
        return out

    n_fit_b = {b: int((fit["b"] == b).sum()) for b in BUCKETS}
    keep_fit = {b: max(1, int(np.ceil(window * n_fit_b[b]))) for b in BUCKETS}
    base_fit = recent_base(fit["s"], fit["b"], fit["t"], keep_fit)
    v_order = np.argsort(c_ts[val_mask], kind="mergesort")
    gamma_dev = {}
    for g in args.gamma_grid:
        _, own, _ = aci_bucketed(base_fit, val["s"][v_order], val["b"][v_order], np.ones(len(v_order), bool),
                                 alpha, g, BUCKETS)
        by = ef._by_bucket(val["s"][v_order] <= own, val["b"][v_order], BUCKETS)
        gamma_dev[str(g)] = max(abs(v["coverage"] - (1 - alpha)) for v in by.values())
    best_dev = min(gamma_dev.values())
    gamma = min(g for g in args.gamma_grid if gamma_dev[str(g)] <= best_dev + args.gamma_tolerance)
    gamma_at_edge = gamma == max(args.gamma_grid) and gamma > 0
    print(f"  validation max deviation by gamma: { {k: round(v, 4) for k, v in gamma_dev.items()} }  -> gamma={gamma}"
          + ("  (GRID EDGE: consider a larger grid)" if gamma_at_edge else ""))

    base_full = recent_base(cs[c_real], c_ib[c_real], c_ts[c_real], n_keep)
    thr_all_sorted, own_sorted, final_alpha = aci_bucketed(base_full, tsc[test_order], t_ib[test_order],
                                                           t_real[test_order], alpha, gamma, BUCKETS)
    thr_all_aci = np.empty_like(thr_all_sorted)
    thr_all_aci[test_order] = thr_all_sorted
    thr_own_aci = np.empty(len(test))
    thr_own_aci[test_order] = own_sorted
    thr_aci = np.where(t_real, thr_own_aci, q_unk)
    cov_aci = tsc <= thr_aci
    aci_degenerate = {"frac_infinite_threshold": float(np.isposinf(thr_own_aci[t_real]).mean()),
                      "frac_empty_threshold": float(np.isneginf(thr_own_aci[t_real]).mean())}
    print(f"  ACI thresholds at +inf (whole catalog) on {100 * aci_degenerate['frac_infinite_threshold']:.2f}% "
          f"and -inf (empty) on {100 * aci_degenerate['frac_empty_threshold']:.2f}% of real-label predictions")

    methods = {
        "M6_static": {"covered": cov_static, "row_vec": lambda rows: np.tile([q6[b] for b in BUCKETS], (len(rows), 1))},
        "M6_ACI": {"covered": cov_aci, "row_vec": lambda rows: thr_all_aci[rows]},
    }
    for lag_days, d in rolling_by_lag.items():
        name = "M6_rolling" if lag_days == 0.0 else f"M6_rolling_lag{lag_days:g}d"
        # default-arg binding: without it every lambda would see the LAST
        # loop iteration's thr_chunks (the classic late-binding closure bug)
        methods[name] = {"covered": d["covered"], "degenerate_frac": d["degenerate_frac"],
                         "row_vec": lambda rows, tc=d["thr_chunks"]: tc[chunk_of[rows]]}

    results = {}
    for name, m in methods.items():
        cov = m["covered"]
        per_chunk = []
        for k in range(args.n_chunks):
            mk = (chunk_of == k) & t_real & (t_ib == "cold")
            per_chunk.append(float(cov[mk].mean()) if mk.any() else None)
        results[name] = {"coverage": coverage_block(cov, t_real, t_unk, t_ib, alpha), "cold_coverage_by_chunk": per_chunk}
        if "degenerate_frac" in m:
            results[name]["degenerate_frac"] = m["degenerate_frac"]

    print("Exact per-candidate set sizes on a fixed test sample...")
    t0 = time.time()
    rng = np.random.default_rng(args.sample_seed)
    sample = rng.choice(len(test), size=min(args.set_size_sample, len(test)), replace=False)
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
    sizes = {n: np.empty(len(sample), dtype=np.int64) for n in methods}
    agree = {n: 0 for n in methods}
    with torch.no_grad():
        for positions, counts in coldness_snapshots(ev_ts, ev_item, test.timestamp[sample], V,
                                                    chunk_size=args.set_size_batch_size):
            rows = sample[positions]
            probs = _masked_softmax(model.score_all_items(test.hist_matrix[rows].to(device)))
            s_sorted, order = aps_scores_all_candidates(probs)
            s_item = scores_in_item_order(s_sorted, order)
            true_idx = test.target_idx[rows].to(device).unsqueeze(1)
            b_idx = bucket_index_right_closed(torch.from_numpy(counts).to(device).double(), item_inner)
            for name, m in methods.items():
                vec = torch.tensor(m["row_vec"](rows), dtype=torch.float64, device=device)  # (B, 3)
                thr = vec.gather(1, b_idx)
                thr[:, UNK_ID] = q_unk
                thr[:, PAD_ID] = float("-inf")
                sizes[name][positions] = set_sizes(s_sorted, order, thr).cpu().numpy()
                in_set = (s_item.gather(1, true_idx) <= thr.gather(1, true_idx)).squeeze(1).cpu().numpy()
                agree[name] += int((in_set == m["covered"][rows]).sum())
    print(f"  ({time.time() - t0:.1f}s)")
    for name in methods:
        z = sizes[name]
        results[name]["set_size"] = {"mean": float(z.mean()), "median": float(np.median(z)),
                                     "mean_frac_of_candidates": float(z.mean()) / (V - 1)}
        results[name]["label_inclusion_agreement"] = agree[name] / len(sample)

    out = {
        "alpha": alpha, "window": window, "window_selection": sel, "n_keep_per_bucket": n_keep,
        "gamma": gamma, "gamma_at_grid_edge": gamma_at_edge, "gamma_validation_max_dev": gamma_dev,
        "gamma_tolerance": args.gamma_tolerance, "aci_degenerate_thresholds": aci_degenerate, "aci_final_alpha": final_alpha,
        "n_chunks": args.n_chunks, "avg_chunk_span_days": span_days, "lag_days_swept": lag_days_list,
        "rolling_thresholds_by_chunk": thr_roll_chunks.tolist(),
        "set_size_sample_n": int(len(sample)), "methods": results,
        "runtime_seconds": time.time() - t_start,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== ONLINE RECALIBRATION (alpha={alpha}, real-item labels) ===")
    print(f"{'method':22s} {'marginal':>9s} {'cold':>7s} {'medium':>7s} {'warm':>7s} {'gap':>7s} {'%cat':>7s} "
          f"{'agree':>7s} {'degen%':>7s}")
    for name, r in results.items():
        c = r["coverage"]
        bi = c["by_item_bucket"]
        degen = r.get("degenerate_frac")
        print(f"{name:22s} {c['real_marginal']:9.3f} {bi['cold']['coverage']:7.3f} {bi['medium']['coverage']:7.3f} "
              f"{bi['warm']['coverage']:7.3f} {c['worst_item_bucket_gap']:7.3f} "
              f"{100 * r['set_size']['mean_frac_of_candidates']:6.1f}% {r['label_inclusion_agreement']:7.4f} "
              + (f"{100 * degen:6.2f}%" if degen is not None else "    -  "))
    print("cold coverage by test chunk:")
    for name, r in results.items():
        print(f"  {name:22s} " + " ".join("  -  " if v is None else f"{v:.3f}" for v in r["cold_coverage_by_chunk"]))
    print(f"\nSaved to {args.out}  ({out['runtime_seconds']:.0f}s)")


if __name__ == "__main__":
    main()