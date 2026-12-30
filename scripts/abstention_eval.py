"""
Bucket-level abstention evaluation for one checkpoint.

For each coldness bucket, decide from calibration data whether to abstain:
the bucket's candidates are removed from every set and a fallback list is
used for its items instead. Reports test coverage, exact set sizes and the
fallback hit rate for each iota in the grid, against a random list.

Usage (--model sasrec | content):

    python scripts/abstention_eval.py --model sasrec \
        --data-dir data/processed/amazon_video_games \
        --checkpoint-dir checkpoints/amazon_video_games \
        --out results/amazon_video_games/abstention_sasrec_seed0.json --device auto

    python scripts/abstention_eval.py --model content \
        --data-dir data/processed/amazon_video_games \
        --checkpoint-dir checkpoints/amazon_video_games_content_seed0 \
        --out results/amazon_video_games/abstention_content_seed0.json --device auto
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
from coldstart.abstention import (  # noqa: E402
    abstained_buckets,
    bucket_share,
    fallback_hit_rates,
    informativeness,
    set_size_after_abstention,
)
from coldstart.conformal import _masked_softmax, calibrate_threshold  # noqa: E402
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import PAD_ID, SASRec, UNK_ID  # noqa: E402
from coldstart.mondrian_recency import mondrian_recent_window_calibrate  # noqa: E402
from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    batched_aps_exact,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)


# ---------------------------------------------------------------- model adapters

def setup_sasrec(args, device, train_df, calib_df, test_df):
    ckpt = Path(args.checkpoint_dir)
    with open(ckpt / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    cfg = json.loads((ckpt / "config.json").read_text())
    V = cfg["num_items"]
    model = SASRec(num_items=V, maxlen=cfg["maxlen"], d_model=cfg["d_model"], num_blocks=cfg["num_blocks"],
                   num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt / "model.pt", map_location=device))
    model.eval()
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    buckets = list(ef.ITEM_BUCKETS)
    cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    tsc = batched_aps_exact(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)
    c_real = calib.target_idx.numpy() != UNK_ID
    t_real = test.target_idx.numpy() != UNK_ID
    c_ts = calib.timestamp.astype(np.float64)
    window, _, q6, _ = ef.select_m6_window(cs, c_real, calib.item_coldness_bucket, c_ts, args.window_grid,
                                           args.alpha, args.min_effective_n)
    q_unk = calibrate_threshold(cs[~c_real], args.alpha)

    lookup = pd.Index(list(vocab.item_to_idx.keys()))

    def encode_events(item_ids):
        pos = lookup.get_indexer(item_ids)
        return np.where(pos >= 0, np.asarray(list(vocab.item_to_idx.values()))[np.maximum(pos, 0)], UNK_ID)

    def probs_fn(hist, ts):
        return _masked_softmax(model.score_all_items(hist))

    def bucket_idx_fn(counts, inner):
        b = bucket_index_right_closed(counts, inner)
        b[:, PAD_ID] = -1
        b[:, UNK_ID] = -1  # the UNK token is one special candidate, never part of an item bucket
        return b

    special = {UNK_ID: q_unk}
    thr_true = np.where(t_real, pd.Series(test.item_coldness_bucket).map(q6).to_numpy(dtype=np.float64), q_unk)
    return dict(model=model, V=V, n_candidates=V - 1, buckets=buckets, calib=calib, test=test, cs=cs, tsc=tsc,
                c_real=c_real, t_real=t_real, window=window, q6=q6, special=special, thr_true=thr_true,
                probs_fn=probs_fn, bucket_idx_fn=bucket_idx_fn, encode_events=encode_events)


def setup_content(args, device, train_df, calib_df, test_df):
    import evaluate_content as ec
    from bucket_sensitivity_eval import select_window
    from coldstart.content.content_data import availability_mask, batched_available_stats, masked_probs

    model, catalog, cfg = ec.load_model(Path(args.checkpoint_dir), device)
    N = catalog.n_items
    first_ts = np.full(N, -np.inf)  # full-catalog protocol, as in evaluate_content.py
    first_ts[PAD_ID] = np.inf
    first_ts_t = torch.as_tensor(first_ts, dtype=torch.float64, device=device)
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, catalog, maxlen=cfg["maxlen"])
    buckets = list(ec.B4)
    c_ts = calib.timestamp.astype(np.float64)
    cs, _, _ = batched_available_stats(model, calib.hist_matrix, calib.target_idx, c_ts, first_ts, device,
                                       args.score_batch_size)
    tsc, _, _ = batched_available_stats(model, test.hist_matrix, test.target_idx, test.timestamp.astype(np.float64),
                                        first_ts, device, args.score_batch_size)
    c_real = np.ones(len(calib), dtype=bool)
    t_real = np.ones(len(test), dtype=bool)
    c_ib = calib.item_coldness_bucket
    window = select_window(cs, c_ib, c_ts, c_real, np.quantile(c_ts, 0.8), args.alpha, args.window_grid, buckets,
                           args.min_effective_n)
    q6 = {k: v["q_hat"] for k, v in mondrian_recent_window_calibrate(cs, c_ib, c_ts, window, args.alpha).items()}

    def encode_events(item_ids):
        return np.array([catalog.encode(i) for i in item_ids], dtype=np.int64)

    def probs_fn(hist, ts):
        return masked_probs(model.score_all_items(hist), availability_mask(ts, first_ts_t))

    def bucket_idx_fn(counts, inner):
        b = torch.where(counts == 0, torch.zeros_like(counts, dtype=torch.long), 1 + bucket_index_right_closed(counts, inner))
        b[:, PAD_ID] = -1
        return b

    thr_true = pd.Series(test.item_coldness_bucket).map(q6).fillna(np.inf).to_numpy(dtype=np.float64)
    return dict(model=model, V=N, n_candidates=N - 1, buckets=buckets, calib=calib, test=test, cs=cs, tsc=tsc,
                c_real=c_real, t_real=t_real, window=window, q6=q6, special={}, thr_true=thr_true,
                probs_fn=probs_fn, bucket_idx_fn=bucket_idx_fn, encode_events=encode_events)


# ---------------------------------------------------------------- the shared pass

@torch.no_grad()
def rank_and_set_pass(S, inst, rows, ev_ts, ev_item, inner, device, batch_size, with_sets):
    """For each row: true item's rank within its own bucket (r_within), that
    bucket's size (n_within); with_sets: exact M6 set size, candidates of each
    bucket in the set, and whether the true item is in the set."""
    buckets = S["buckets"]
    col = {b: j for j, b in enumerate(buckets)}
    true_b = np.array([col.get(b, -1) for b in inst.item_coldness_bucket[rows]])
    out = {"r_within": np.zeros(len(rows), np.int64), "n_within": np.zeros(len(rows), np.int64),
           "own_bucket_match": np.zeros(len(rows), bool)}
    if with_sets:
        out.update(size=np.zeros(len(rows), np.int64), in_set=np.zeros(len(rows), bool),
                   incl={b: np.zeros(len(rows), np.int64) for b in buckets})
        q_vec = torch.tensor([S["q6"].get(b, np.inf) for b in buckets] + [float("-inf")], dtype=torch.float64,
                             device=device)  # last slot: non-bucket candidates default to -inf
    for positions, counts in coldness_snapshots(ev_ts, ev_item, inst.timestamp[rows], S["V"], chunk_size=batch_size):
        r_rows = rows[positions]
        hist = inst.hist_matrix[r_rows].to(device)
        ts = torch.as_tensor(inst.timestamp[r_rows].astype(np.float64), device=device)
        probs = S["probs_fn"](hist, ts)
        bidx = S["bucket_idx_fn"](torch.from_numpy(counts).to(device).double(), inner)
        tgt = inst.target_idx[r_rows].to(device).unsqueeze(1)
        tb = torch.as_tensor(true_b[positions], device=device).unsqueeze(1)
        same = (bidx == tb) & (tb >= 0)
        p_true = probs.gather(1, tgt)
        # the true item must itself be a candidate of its label's bucket, or its within-bucket rank is meaningless
        out["own_bucket_match"][positions] = ((bidx.gather(1, tgt) == tb) & (tb >= 0)).squeeze(1).cpu().numpy()
        out["n_within"][positions] = same.sum(1).cpu().numpy()
        out["r_within"][positions] = (((probs > p_true) & same).sum(1) + 1).cpu().numpy()
        if with_sets:
            s_sorted, order = aps_scores_all_candidates(probs)
            s_item = scores_in_item_order(s_sorted, order)
            thr = q_vec[torch.where(bidx >= 0, bidx, torch.full_like(bidx, len(buckets)))]
            for col_id, q in S["special"].items():
                thr[:, col_id] = q
            thr[:, PAD_ID] = float("-inf")
            out["size"][positions] = set_sizes(s_sorted, order, thr).cpu().numpy()
            in_set_all = s_item <= thr
            for j, b in enumerate(buckets):
                out["incl"][b][positions] = (in_set_all & (bidx == j)).sum(1).cpu().numpy()
            out["in_set"][positions] = in_set_all.gather(1, tgt).squeeze(1).cpu().numpy()
    return out, true_b


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["sasrec", "content"])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--iota", type=float, default=0.1, help="primary abstention threshold")
    parser.add_argument("--iota-grid", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--min-share", type=float, default=0.05,
                        help="abstain only on buckets whose expected share of a set is at least this fraction of the "
                             "catalog")
    parser.add_argument("--fallback-sizes", type=int, nargs="+", default=[10, 100, 1000])
    parser.add_argument("--window-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--per-bucket-sample", type=int, default=20_000)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    alpha = args.alpha
    iotas = sorted(set([args.iota, *args.iota_grid]))
    t_start = time.time()
    device = ef.pick_device(args.device)
    rng = np.random.default_rng(args.seed)

    data_dir = Path(args.data_dir)
    train_df = pd.read_parquet(data_dir / "train.parquet")
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    print(f"Setting up the {args.model} model, its scores and M6 (as in the paper)...")
    S = (setup_sasrec if args.model == "sasrec" else setup_content)(args, device, train_df, calib_df, test_df)
    calib, test, buckets = S["calib"], S["test"], S["buckets"]
    item_edges = ef.calib_edges(calib.item_coldness)
    for name, inst in (("calib", calib), ("test", test)):
        ef.check_stored_labels(f"{name} item", inst.item_coldness, inst.item_coldness_bucket, item_edges)
    inner = torch.tensor(item_edges[1:-1], dtype=torch.float64, device=device)
    print(f"  M6 window {S['window']}; thresholds " + ", ".join(f"{b} {S['q6'].get(b, np.inf):.4f}" for b in buckets))

    all_df = pd.concat([train_df[["item_id", "timestamp"]], calib_df[["item_id", "timestamp"]],
                        test_df[["item_id", "timestamp"]]], ignore_index=True)
    ev_item = S["encode_events"](all_df["item_id"].to_numpy()).astype(np.int64)
    ev_order = np.argsort(all_df["timestamp"].to_numpy(), kind="mergesort")
    ev_ts, ev_item = all_df["timestamp"].to_numpy()[ev_order], ev_item[ev_order]
    del all_df

    c_ts = calib.timestamp.astype(np.float64)
    cut = np.quantile(c_ts, 0.8)
    c_ib, t_ib = calib.item_coldness_bucket, test.item_coldness_bucket

    def calib_kappa(mask):
        rows_ = []
        for b in buckets:
            idx = np.where(S["c_real"] & (c_ib == b) & mask)[0]
            rows_.append(idx if len(idx) <= args.per_bucket_sample else rng.choice(idx, args.per_bucket_sample, replace=False))
        rows_ = np.sort(np.concatenate(rows_))
        res, tb = rank_and_set_pass(S, calib, rows_, ev_ts, ev_item, inner, device, args.batch_size, with_sets=False)
        return res, tb

    # ---------------- 2. decision on the most recent 20% of the calibration window
    print("Decision: informativeness per bucket on the most recent 20% of the calibration window...")
    t0 = time.time()
    dec, dec_tb = calib_kappa(c_ts >= cut)
    early, early_tb = calib_kappa(c_ts < cut)
    kappa_early = {}
    for j, b in enumerate(buckets):
        m = (early_tb == j) & early["own_bucket_match"]
        info = informativeness(early["r_within"][m] / early["n_within"][m], alpha) if m.any() else None
        kappa_early[b] = info["kappa"] if info else None
    kappa_fit, share_fit = {}, {}
    dec_mismatch = int(((dec_tb >= 0) & ~dec["own_bucket_match"]).sum())
    for j, b in enumerate(buckets):
        m = (dec_tb == j) & dec["own_bucket_match"]
        info = informativeness(dec["r_within"][m] / dec["n_within"][m], alpha) if m.any() else None
        if info is not None:
            info["mean_bucket_size"] = float(dec["n_within"][m].mean())
            info["share_of_catalog"] = bucket_share(info["list_fraction"], info["mean_bucket_size"], S["n_candidates"])
        kappa_fit[b] = info
        share_fit[b] = info["share_of_catalog"] if info else None
    print(f"  ({time.time() - t0:.0f}s)  " + ", ".join(
        f"{b}: kappa {v['kappa']:.3f}, share {100 * v['share_of_catalog']:.1f}%" if v else f"{b}: no data"
        for b, v in kappa_fit.items()))

    # ---------------- 3. test
    print("Test: exact sets, per-bucket contents, within-bucket ranks...")
    t0 = time.time()
    size_rows = rng.choice(len(test), size=min(args.set_size_sample, len(test)), replace=False)
    bucket_rows = []
    for b in buckets:
        idx = np.where(S["t_real"] & (t_ib == b))[0]
        bucket_rows.append(idx if len(idx) <= args.per_bucket_sample else rng.choice(idx, args.per_bucket_sample, replace=False))
    rows = np.unique(np.concatenate([size_rows, *bucket_rows]))
    tst, tst_tb = rank_and_set_pass(S, test, rows, ev_ts, ev_item, inner, device, args.batch_size, with_sets=True)
    in_size = np.isin(rows, size_rows)
    in_bucket_sample = np.isin(rows, np.concatenate(bucket_rows))
    covered = S["tsc"] <= S["thr_true"]
    agreement = float(np.mean(tst["in_set"][in_size] == covered[rows[in_size]]))
    print(f"  ({time.time() - t0:.0f}s)  exact-set agreement {agreement:.4f}")

    per_bucket_test = {}
    tst_mismatch = int((in_bucket_sample & (tst_tb >= 0) & ~tst["own_bucket_match"]).sum())
    for j, b in enumerate(buckets):
        m = in_bucket_sample & (tst_tb == j) & tst["own_bucket_match"]
        if not m.any():
            continue
        info = informativeness(tst["r_within"][m] / tst["n_within"][m], alpha)
        incl_own = tst["incl"][b][m].astype(np.float64)
        per_bucket_test[b] = {"kappa_test": info["kappa"], "median_norm_rank": info["median_norm_rank"],
                              "floor_ratio_m6": float(incl_own.mean() / ((1 - alpha) * tst["n_within"][m].mean())),
                              "n": int(m.sum())}

    # ---------------- 4. every iota
    real = S["t_real"]
    n_real = int(real.sum())
    size_total = tst["size"][in_size]
    incl_size = {b: tst["incl"][b][in_size] for b in buckets}
    kappa = {b: (v["kappa"] if v else None) for b, v in kappa_fit.items()}
    by_iota = {}
    for iota in iotas:
        A = abstained_buckets(kappa, iota, share_fit, args.min_share)
        kept = [b for b in buckets if b not in A]
        in_kept = real & np.isin(t_ib, kept)
        after = set_size_after_abstention(size_total, incl_size, A)
        fb = {}
        for b in A:
            j = buckets.index(b)
            m = in_bucket_sample & (tst_tb == j) & tst["own_bucket_match"]
            fb[b] = fallback_hit_rates(tst["r_within"][m], tst["n_within"][m], args.fallback_sizes)
        by_iota[str(iota)] = {
            "abstained": A, "kept": kept,
            "share_of_real_labels_guaranteed": float(in_kept.sum() / n_real),
            "coverage_guaranteed_scope": float(covered[in_kept].mean()) if in_kept.any() else None,
            "coverage_by_kept_bucket": {b: float(covered[real & (t_ib == b)].mean()) for b in kept if (real & (t_ib == b)).any()},
            "set_size_before": {"mean": float(size_total.mean()), "frac": float(size_total.mean() / S["n_candidates"])},
            "set_size_after": {"mean": float(after.mean()), "median": float(np.median(after)),
                               "frac": float(after.mean() / S["n_candidates"])},
            "fallback": fb,
        }

    out = {"model": args.model, "checkpoint": str(args.checkpoint_dir), "alpha": alpha, "primary_iota": args.iota,
           "min_share": args.min_share,
           "m6_window": S["window"], "m6_thresholds": {b: float(S["q6"].get(b, np.inf)) for b in buckets},
           "n_candidates": S["n_candidates"], "n_real_test_labels": n_real, "n_test": len(test),
           "decision_slice": "most recent 20% of the calibration window", "decision": kappa_fit,
           "kappa_first_80pct_of_calibration": kappa_early,
           "test_per_bucket": per_bucket_test, "label_inclusion_agreement": agreement,
           "own_bucket_mismatches": {"decision": dec_mismatch, "test": tst_mismatch},
           "m6_coverage_by_bucket": {b: float(covered[real & (t_ib == b)].mean()) for b in buckets if (real & (t_ib == b)).any()},
           "by_iota": by_iota, "runtime_seconds": time.time() - t_start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

    print(f"\n=== ABSTENTION ({args.model}, alpha={alpha}, catalog {S['n_candidates']:,} candidates) ===")
    print(f"true items outside their own bucket (should be 0): decision {dec_mismatch}, test {tst_mismatch}")
    print(f"{'bucket':10s} {'kappa early':>12s} {'kappa (decide)':>15s} {'share':>7s} {'kappa (test)':>13s} {'floor ratio':>12s} {'M6 coverage':>12s}")
    for b in buckets:
        kf = kappa_fit.get(b)
        pt = per_bucket_test.get(b, {})
        ke = kappa_early.get(b)
        print(f"{b:10s} {ke if ke is not None else float('nan'):12.3f} {kf['kappa'] if kf else float('nan'):15.3f} "
              f"{100 * kf['share_of_catalog'] if kf else float('nan'):6.1f}% "
              f"{pt.get('kappa_test', float('nan')):13.3f} "
              f"{pt.get('floor_ratio_m6', float('nan')):12.3f} {out['m6_coverage_by_bucket'].get(b, float('nan')):12.3f}")
    for iota, r in by_iota.items():
        tag = "  <- primary" if float(iota) == args.iota else ""
        cg = r['coverage_guaranteed_scope']
        print(f"iota={iota}: abstain {r['abstained'] or 'none'}; guaranteed {100 * r['share_of_real_labels_guaranteed']:.1f}% "
              f"of real labels at coverage {'n/a' if cg is None else f'{cg:.3f}'}; set size "
              f"{100 * r['set_size_before']['frac']:.1f}% -> {100 * r['set_size_after']['frac']:.1f}% of catalog{tag}")
        for b, f in r["fallback"].items():
            print(f"    fallback [{b}]: " + "  ".join(f"top-{e} hits {100 * v['hit_rate']:.2f}% (random {100 * v['random_list_rate']:.2f}%)"
                                               for e, v in f.items()))
    print(f"\nSaved to {args.out}  ({out['runtime_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
