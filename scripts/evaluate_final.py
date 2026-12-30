"""
Evaluation of every method on one checkpoint. The numbers in the paper
come from this script.

  - APS and LAC (1 - p(y|h), Sadinle et al. 2019) nonconformity scores.
  - APS scores for calibration and test are computed with the same float64,
    sorted, tie-aware routine used for candidate sets
    (coldstart.set_size.batched_aps_exact). Zero-shot users share one
    prediction, so many rows share one score; using one routine avoids
    threshold-tie mismatches without a tolerance.
  - tau and window grids extend down to 0.002 (and include 0.005 and 0.01).
  - M6: plain Mondrian calibrated on only each bucket's most recent window
    (coldstart.mondrian_recency.mondrian_recent_window_calibrate), with tau
    and window selected on the same validation slice.
  - An alpha sweep (default 0.05 / 0.1 / 0.2) for M1, M2-item, M5 and M6,
    with tau / window re-selected per alpha on the validation slice.
  - A bucket with no real-label calibration examples gets threshold +inf
    (include all its candidates, the only choice that stays valid without
    data), reported under buckets_without_real_calibration.

Hyperparameters are chosen on the last 20% of the calibration window, never
on test. Set sizes are exact: each candidate is compared against its OWN
threshold (coldstart.set_size). Sanity checks: stored bucket labels must
match raw coldness; label_inclusion_agreement must be ~1.0.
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

from coldstart.conformal import (  # noqa: E402
    _masked_softmax,
    batched_nonconformity_scores,
    calibrate_threshold,
)
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import PAD_ID, SASRec, UNK_ID  # noqa: E402
from coldstart.mondrian import mondrian_calibrate  # noqa: E402
from coldstart.mondrian_recency import (  # noqa: E402
    mondrian_recency_weighted_calibrate,
    mondrian_recent_window_calibrate,
)
from coldstart.recency_weighted import (  # noqa: E402
    effective_sample_size,
    recency_weighted_calibrate,
    recency_weights,
)
from coldstart.set_size import (  # noqa: E402
    aps_scores_all_candidates,
    batched_aps_exact,
    bin_index_left_closed,
    bucket_index_right_closed,
    coldness_snapshots,
    scores_in_item_order,
    set_sizes,
)
from coldstart.weighted_conformal import (  # noqa: E402
    estimate_density_ratio_bins,
    weighted_calibrate_by_bin,
)

ITEM_BUCKETS = ["cold", "medium", "warm"]
USER_BUCKETS = ["zero_shot", "cold", "medium", "warm"]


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


# ---------------------------------------------------------------- buckets

def calib_edges(calib_coldness: np.ndarray, n_buckets: int = 3) -> np.ndarray:
    """Exactly the edge rule of coldstart.splits.assign_coldness_buckets."""
    nz = calib_coldness[calib_coldness > 0]
    edges = np.quantile(nz, np.linspace(0, 1, n_buckets + 1))
    edges[0] = 0
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) != n_buckets + 1:
        raise ValueError(f"degenerate coldness edges: {edges}")
    return edges


def check_stored_labels(name: str, raw: np.ndarray, stored: np.ndarray, edges: np.ndarray) -> None:
    idx = np.searchsorted(edges[1:-1], raw, side="left")
    recomputed = np.array(ITEM_BUCKETS, dtype=object)[idx]
    recomputed[raw == 0] = "zero_shot"
    n_bad = int((recomputed != stored).sum())
    if n_bad:
        raise ValueError(f"{name}: {n_bad} stored bucket labels disagree with raw coldness + calib edges")


# ---------------------------------------------------------------- metrics

def _by_bucket(covered: np.ndarray, buckets: np.ndarray, names: list) -> dict:
    out = {}
    for b in names:
        m = buckets == b
        if m.any():
            out[b] = {"n": int(m.sum()), "coverage": float(covered[m].mean())}
    return out


def coverage_report(covered, real_mask, unk_mask, user_b, item_b, alpha) -> dict:
    by_item = _by_bucket(covered[real_mask], item_b[real_mask], ITEM_BUCKETS)
    return {
        "marginal_all_labels": float(covered.mean()),
        "real": {
            "n": int(real_mask.sum()),
            "marginal": float(covered[real_mask].mean()),
            "by_item_bucket": by_item,
            "by_user_bucket": _by_bucket(covered[real_mask], user_b[real_mask], USER_BUCKETS),
            "worst_item_bucket_gap": (1 - alpha) - min(v["coverage"] for v in by_item.values()),
        },
        "unk": {
            "n": int(unk_mask.sum()),
            "marginal": float(covered[unk_mask].mean()) if unk_mask.any() else None,
        },
    }


def label_thresholds(spec: dict, user_b, item_b, bin_idx, unk_mask) -> np.ndarray:
    """Threshold of each instance's TRUE label under a method spec."""
    kind, q = spec["kind"], spec["q_real"]
    if kind == "scalar":
        thr = np.full(len(unk_mask), q, dtype=np.float64)
    elif kind == "user_bucket":
        thr = pd.Series(user_b).map(q).fillna(np.inf).to_numpy(dtype=np.float64, copy=True)
    elif kind == "item_bucket":
        thr = pd.Series(item_b).map(q).fillna(np.inf).to_numpy(dtype=np.float64, copy=True)
    elif kind == "item_bin":
        thr = np.array(q, dtype=np.float64)[bin_idx].copy()
    else:
        raise ValueError(kind)
    thr[unk_mask] = spec["q_unk"]
    if np.isnan(thr).any():
        raise ValueError(f"missing thresholds for {spec['name']}")
    return thr


def candidate_thresholds(spec, counts_f, row_user_b, vocab_size, device, item_inner, bin_inner, n_bins):
    """(B, V) threshold of EVERY candidate for a chunk of instances."""
    b = counts_f.shape[0]
    kind, q = spec["kind"], spec["q_real"]
    if kind == "scalar":
        thr = torch.full((b, vocab_size), float(q), dtype=torch.float64, device=device)
    elif kind == "user_bucket":
        per_row = torch.tensor([q.get(u, float("inf")) for u in row_user_b], dtype=torch.float64, device=device)
        thr = per_row.unsqueeze(1).expand(b, vocab_size).clone()
    elif kind == "item_bucket":
        q_arr = torch.tensor([q.get(name, float("inf")) for name in ITEM_BUCKETS], dtype=torch.float64, device=device)
        thr = q_arr[bucket_index_right_closed(counts_f, item_inner)]
    elif kind == "item_bin":
        q_arr = torch.tensor(np.asarray(q, dtype=np.float64), device=device)
        thr = q_arr[bin_index_left_closed(counts_f, bin_inner, n_bins)]
    else:
        raise ValueError(kind)
    thr[:, UNK_ID] = spec["q_unk"]
    thr[:, PAD_ID] = float("-inf")
    return thr


# ---------------------------------------------------------------- calibrators

def cal_m2(s, b, t, p, a):
    return {k: v["q_hat"] for k, v in mondrian_calibrate(s, b, a).items()}


def cal_m4(s, b, t, p, a):
    return recency_weighted_calibrate(s, recency_weights(t, p), a)


def cal_m5(s, b, t, p, a):
    return {k: v["q_hat"] for k, v in mondrian_recency_weighted_calibrate(s, b, t, p, a).items()}


def cal_m6(s, b, t, p, a):
    return {k: v["q_hat"] for k, v in mondrian_recent_window_calibrate(s, b, t, p, a).items()}


def _val_dev(q, s_val, b_val, alpha):
    covered = s_val <= (q if not isinstance(q, dict) else pd.Series(b_val).map(q).fillna(np.inf).to_numpy())
    by = _by_bucket(covered, b_val, ITEM_BUCKETS)
    return max(abs(v["coverage"] - (1 - alpha)) for v in by.values()), by


def select_param(calibrator, grid, fit, val, alpha, eligible=None) -> dict:
    """Fit on the first 80% of the calibration window, pick the grid
    value with the smallest max |bucket coverage - (1 - alpha)| on the
    last 20%. Ties go to the LARGER value (milder recency).

    `eligible` (optional) restricts which values may be SELECTED -- the
    minimum-effective-sample-size floor (see --min-effective-n). Every
    grid value is still scored and reported, so the sensitivity
    analysis is unaffected; only the choice is restricted. If no value
    is eligible, the largest (mildest) value is used and flagged."""
    rows = {}
    for p in grid:
        q = calibrator(fit["s"], fit["b"], fit["t"], p, alpha)
        dev, by = _val_dev(q, val["s"], val["b"], alpha)
        rows[str(p)] = {"max_abs_dev": dev, "by_item_bucket": by,
                        "eligible": True if eligible is None else p in eligible}
    pool = list(grid) if eligible is None else [p for p in grid if p in eligible]
    no_eligible = not pool
    if no_eligible:
        pool = [max(grid)]
    best = min(sorted(pool, reverse=True), key=lambda p: rows[str(p)]["max_abs_dev"])
    return {"per_param": rows, "selected": best, "at_grid_boundary": best == min(pool),
            "excluded_by_min_effective_n": [p for p in grid if p not in pool],
            "no_value_met_floor": no_eligible}


def select_m6_window(cs, c_real, c_ib, c_ts, window_grid, alpha, min_effective_n):
    """
    M6's window chosen EXACTLY as main() chooses it, for reuse by every
    robustness script (floor check, bucket sensitivity, cluster
    bootstrap, online recalibration, RAPS): validation split at the 80% time quantile
    of ALL calibration instances, real-label rows only, the
    minimum-effective-n eligibility floor, and select_param's rule.

    Returns (window, selection report, {bucket: threshold}, {bucket: kept count}).
    """
    cut = np.quantile(c_ts, 0.8)
    fit_m, val_m = c_real & (c_ts < cut), c_real & (c_ts >= cut)
    fit = {"s": cs[fit_m], "b": c_ib[fit_m], "t": c_ts[fit_m]}
    val = {"s": cs[val_m], "b": c_ib[val_m]}
    n_b = {b: int((c_real & (c_ib == b)).sum()) for b in ITEM_BUCKETS}

    def kept(w):
        return {b: max(1, int(np.ceil(w * n_b[b]))) for b in ITEM_BUCKETS}

    eligible = [w for w in window_grid if min(kept(w).values()) >= min_effective_n]
    sel = select_param(cal_m6, window_grid, fit, val, alpha, eligible)
    w = sel["selected"]
    return w, sel, cal_m6(cs[c_real], c_ib[c_real], c_ts[c_real], w, alpha), kept(w)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--scores", nargs="+", default=["aps", "lac"], choices=["aps", "lac"])
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    parser.add_argument("--primary-alpha", type=float, default=0.1)
    parser.add_argument("--tau-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    parser.add_argument("--window-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--m3-bins", type=int, default=20)
    parser.add_argument("--min-effective-n", type=float, default=1000,
                        help="a tau/omega value is eligible for SELECTION only if every item bucket keeps at "
                             "least this many effective calibration examples on the full calibration window "
                             "(kept examples for M6, Kish effective sample size for M4/M5). 1,000 keeps the "
                             "threshold's own coverage noise, sqrt(alpha(1-alpha)/n), at or below 1 point at "
                             "alpha = 0.1. Set 0 to disable.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--set-size-batch-size", type=int, default=256)
    parser.add_argument("--sample-seed", type=int, default=0,
                        help="keep fixed across checkpoints so every seed is sized on the same instances")
    args = parser.parse_args()
    if args.primary_alpha not in args.alphas:
        raise ValueError("--primary-alpha must be one of --alphas")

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
    n_candidates = V - 1  # every catalog entry except PAD: vocabulary items plus UNK
    model = SASRec(num_items=V, maxlen=cfg["maxlen"], d_model=cfg["d_model"], num_blocks=cfg["num_blocks"],
                   num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    model.eval()
    print(f"  checkpoint seed={cfg.get('seed')}  vocab={V:,}")

    print("Building calib/test instances...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    print(f"  calib={len(calib):,}  test={len(test):,}")

    item_edges = calib_edges(calib.item_coldness)
    user_edges = calib_edges(calib.user_coldness)
    for name, inst in (("calib", calib), ("test", test)):
        check_stored_labels(f"{name} item", inst.item_coldness, inst.item_coldness_bucket, item_edges)
        check_stored_labels(f"{name} user", inst.user_coldness, inst.user_coldness_bucket, user_edges)
    print(f"  bucket labels verified; item edges {item_edges[1:-1]}, user edges {user_edges[1:-1]}")

    c_unk = calib.target_idx.numpy() == UNK_ID
    c_real = ~c_unk
    t_unk = test.target_idx.numpy() == UNK_ID
    t_real = ~t_unk
    c_ib, c_ub = calib.item_coldness_bucket, calib.user_coldness_bucket
    t_ib, t_ub = test.item_coldness_bucket, test.user_coldness_bucket
    c_ts = calib.timestamp.astype(np.float64)

    # validation slice of the calibration window (real-item labels only)
    cut = np.quantile(c_ts, 0.8)
    fit_mask = c_real & (c_ts < cut)
    val_mask = c_real & (c_ts >= cut)
    validation_split = {"cutoff_timestamp": float(cut), "n_fit": int(fit_mask.sum()), "n_val": int(val_mask.sum())}

    # M3 bins depend on coldness only, so they are shared by both scores
    bins = estimate_density_ratio_bins(calib.item_coldness[c_real], test.item_coldness[t_real], n_bins=args.m3_bins)
    n_bins = len(bins.clipped_ratio_per_bin)
    t_bin = np.clip(np.digitize(test.item_coldness, bins.bin_edges[1:-1]), 0, n_bins - 1)

    # weights/windows depend on timestamps only, so these diagnostics are shared too
    ess = {f"M4_tau{tau}": effective_sample_size(recency_weights(c_ts[c_real], tau)) for tau in args.tau_grid}
    for tau in args.tau_grid:
        ess[f"M5_tau{tau}"] = {}
        for b in ITEM_BUCKETS:
            m = c_real & (c_ib == b)
            ess[f"M5_tau{tau}"][b] = effective_sample_size(recency_weights(c_ts[m], tau))
    window_n_kept = {
        str(w): {b: int(max(1, np.ceil(w * int((c_real & (c_ib == b)).sum())))) for b in ITEM_BUCKETS}
        for w in args.window_grid
    }
    floor = args.min_effective_n
    eligible_m4 = [t for t in args.tau_grid if ess[f"M4_tau{t}"] >= floor]
    eligible_m5 = [t for t in args.tau_grid if min(ess[f"M5_tau{t}"].values()) >= floor]
    eligible_m6 = [w for w in args.window_grid if min(window_n_kept[str(w)].values()) >= floor]
    print(f"  min-effective-n floor {floor:g}: eligible tau for M5 {eligible_m5}, windows for M6 {eligible_m6}")

    per_score = {}
    for score in args.scores:
        print(f"\n[{score.upper()}] scoring calibration and test sets...")
        if score == "aps":
            cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
            tsc = batched_aps_exact(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)
        else:
            cs = batched_nonconformity_scores(model, calib.hist_matrix, calib.target_idx, device,
                                              args.score_batch_size, score=score)
            tsc = batched_nonconformity_scores(model, test.hist_matrix, test.target_idx, device,
                                               args.score_batch_size, score=score)
        fit = {"s": cs[fit_mask], "b": c_ib[fit_mask], "t": c_ts[fit_mask]}
        val = {"s": cs[val_mask], "b": c_ib[val_mask]}

        specs, selection, headline = [], {}, {}
        for alpha in args.alphas:
            a = f"@a{alpha}"
            primary = alpha == args.primary_alpha
            q_unk = calibrate_threshold(cs[c_unk], alpha)
            sel = {
                "reference_M2_item_max_abs_dev": _val_dev(cal_m2(fit["s"], fit["b"], None, None, alpha),
                                                         val["s"], val["b"], alpha)[0],
                "M5_tau": select_param(cal_m5, args.tau_grid, fit, val, alpha, eligible_m5),
                "M6_window": select_param(cal_m6, args.window_grid, fit, val, alpha, eligible_m6),
            }
            if primary:
                sel["M4_tau"] = select_param(cal_m4, args.tau_grid, fit, val, alpha, eligible_m4)
            selection[str(alpha)] = sel
            tau5, win6 = sel["M5_tau"]["selected"], sel["M6_window"]["selected"]
            print(f"  alpha={alpha}: selected M5 tau={tau5}{' (GRID EDGE)' if sel['M5_tau']['at_grid_boundary'] else ''}"
                  f"  M6 window={win6}{' (GRID EDGE)' if sel['M6_window']['at_grid_boundary'] else ''}"
                  + (f"  M4 tau={sel['M4_tau']['selected']}" if primary else ""))

            m1 = calibrate_threshold(cs, alpha)
            specs.append({"name": "M1_standard" + a, "kind": "scalar", "q_real": m1, "q_unk": m1})
            specs.append({"name": "M2_mondrian_item" + a, "kind": "item_bucket", "q_unk": q_unk,
                          "q_real": cal_m2(cs[c_real], c_ib[c_real], None, None, alpha)})
            taus = args.tau_grid if primary else [tau5]
            wins = args.window_grid if primary else [win6]
            for tau in taus:
                specs.append({"name": f"M5_mondrian_recency_tau{tau}" + a, "kind": "item_bucket", "q_unk": q_unk,
                              "q_real": cal_m5(cs[c_real], c_ib[c_real], c_ts[c_real], tau, alpha)})
            for w in wins:
                specs.append({"name": f"M6_mondrian_window{w}" + a, "kind": "item_bucket", "q_unk": q_unk,
                              "q_real": cal_m6(cs[c_real], c_ib[c_real], c_ts[c_real], w, alpha)})
            hl = {"M1_standard": "M1_standard" + a, "M2_mondrian_item": "M2_mondrian_item" + a,
                  "M5_mondrian_recency_selected": f"M5_mondrian_recency_tau{tau5}" + a,
                  "M6_mondrian_window_selected": f"M6_mondrian_window{win6}" + a}
            if primary:
                specs.append({"name": "M2_mondrian_user" + a, "kind": "user_bucket", "q_unk": q_unk,
                              "q_real": {k: v["q_hat"] for k, v in mondrian_calibrate(cs[c_real], c_ub[c_real], alpha).items()}})
                q_bins = weighted_calibrate_by_bin(cs[c_real], bins.clipped_ratio_per_bin[bins.calib_bin_idx],
                                                   n_test_bins=n_bins, ratio_per_bin=bins.clipped_ratio_per_bin,
                                                   alpha=alpha)
                specs.append({"name": "M3_shift_weighted_oracle" + a, "kind": "item_bin", "q_real": q_bins,
                              "q_unk": q_unk})
                for tau in args.tau_grid:
                    specs.append({"name": f"M4_recency_tau{tau}" + a, "kind": "scalar", "q_unk": q_unk,
                                  "q_real": cal_m4(cs[c_real], None, c_ts[c_real], tau, alpha)})
                hl |= {"M2_mondrian_user": "M2_mondrian_user" + a,
                       "M3_shift_weighted_oracle": "M3_shift_weighted_oracle" + a,
                       "M4_recency_selected": f"M4_recency_tau{sel['M4_tau']['selected']}" + a}
            headline[str(alpha)] = hl

        alpha_of = {s["name"]: float(s["name"].split("@a")[1]) for s in specs}
        missing = {s["name"]: [b for b in (ITEM_BUCKETS if s["kind"] == "item_bucket" else USER_BUCKETS)
                               if b not in s["q_real"]]
                   for s in specs if s["kind"] in ("item_bucket", "user_bucket")}
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            print(f"  WARNING: buckets with no real-label calibration data (threshold = +inf): {missing}")
        results, covered = {}, {}
        for spec in specs:
            thr = label_thresholds(spec, t_ub, t_ib, t_bin, t_unk)
            covered[spec["name"]] = tsc <= thr
            results[spec["name"]] = {"coverage": coverage_report(covered[spec["name"]], t_real, t_unk, t_ub, t_ib,
                                                                 alpha_of[spec["name"]])}
        per_score[score] = {"specs": specs, "selection": selection, "headline": headline,
                            "results": results, "covered": covered, "missing": missing}

    print("\nExact per-candidate set sizes on a fixed test sample (all scores, all methods)...")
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
    bin_inner = torch.tensor(bins.bin_edges[1:-1], dtype=torch.float64, device=device)
    sizes = {sc: {s["name"]: np.empty(len(sample), dtype=np.int64) for s in d["specs"]} for sc, d in per_score.items()}
    agree = {sc: {s["name"]: 0 for s in d["specs"]} for sc, d in per_score.items()}

    with torch.no_grad():
        for positions, counts in coldness_snapshots(ev_ts, ev_item, test.timestamp[sample], V,
                                                    chunk_size=args.set_size_batch_size):
            rows = sample[positions]
            hist = test.hist_matrix[rows].to(device)
            probs = _masked_softmax(model.score_all_items(hist))
            true_idx = test.target_idx[rows].to(device).unsqueeze(1)
            counts_f = torch.from_numpy(counts).to(device).double()
            row_user_b = t_ub[rows]
            if "aps" in per_score:
                s_sorted, order = aps_scores_all_candidates(probs)
                s_aps = scores_in_item_order(s_sorted, order)
            if "lac" in per_score:
                s_lac = 1.0 - probs.double()
            for sc, d in per_score.items():
                s_item = s_aps if sc == "aps" else s_lac
                s_true = s_item.gather(1, true_idx)
                for spec in d["specs"]:
                    thr = candidate_thresholds(spec, counts_f, row_user_b, V, device, item_inner, bin_inner, n_bins)
                    if sc == "aps":
                        z = set_sizes(s_sorted, order, thr)
                    else:
                        z = (s_lac <= thr).sum(dim=1)
                    sizes[sc][spec["name"]][positions] = z.cpu().numpy()
                    in_set = (s_true <= thr.gather(1, true_idx)).squeeze(1).cpu().numpy()
                    agree[sc][spec["name"]] += int((in_set == d["covered"][spec["name"]][rows]).sum())
    print(f"  sized {len(sample):,} instances x {n_candidates:,} candidates "
          f"x {sum(len(d['specs']) for d in per_score.values())} (score, method) pairs ({time.time() - t0:.1f}s)")

    s_ub = t_ub[sample]
    out_scores = {}
    for sc, d in per_score.items():
        for spec in d["specs"]:
            z = sizes[sc][spec["name"]]
            r = d["results"][spec["name"]]
            r["set_size"] = {
                "mean": float(z.mean()), "median": float(np.median(z)), "p90": float(np.percentile(z, 90)),
                "mean_frac_of_candidates": float(z.mean()) / n_candidates,
                "by_user_bucket": {b: float(z[s_ub == b].mean()) for b in USER_BUCKETS if (s_ub == b).any()},
            }
            r["label_inclusion_agreement"] = agree[sc][spec["name"]] / len(sample)
            q = spec["q_real"]
            r["thresholds"] = {"real": (list(map(float, q)) if isinstance(q, np.ndarray) else q), "unk": spec["q_unk"]}
        out_scores[sc] = {
            "buckets_without_real_calibration": d["missing"],
            "selection": d["selection"],
            "headline": {alpha: {label: d["results"][name] | {"method": name} for label, name in hl.items()}
                         for alpha, hl in d["headline"].items()},
            "all_methods": d["results"],
        }

    out = {
        "version": 3,
        "data_dir": str(data_dir), "checkpoint_dir": str(ckpt_dir), "checkpoint_seed": cfg.get("seed"),
        "alphas": args.alphas, "primary_alpha": args.primary_alpha,
        "tau_grid": args.tau_grid, "window_grid": args.window_grid,
        "n_calib": len(calib), "n_test": len(test),
        "n_calib_real": int(c_real.sum()), "n_test_real": int(t_real.sum()), "n_candidates": n_candidates,
        "item_bucket_edges": list(map(float, item_edges)), "user_bucket_edges": list(map(float, user_edges)),
        "validation_split": validation_split,
        "m3_clipped_ratio_range": [float(bins.clipped_ratio_per_bin.min()), float(bins.clipped_ratio_per_bin.max())],
        "effective_sample_size": ess, "window_n_kept": window_n_kept,
        "min_effective_n": floor,
        "eligible": {"M4_tau": eligible_m4, "M5_tau": eligible_m5, "M6_window": eligible_m6},
        "set_size_sample_n": int(len(sample)), "set_size_sample_seed": args.sample_seed,
        "scores": out_scores,
        "runtime_seconds": time.time() - t_start,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    for sc in out_scores:
        print(f"\n=== {sc.upper()}  alpha={args.primary_alpha}  (real-item labels) ===")
        print(f"{'method':32s} {'marginal':>9s} {'cold':>7s} {'medium':>7s} {'warm':>7s} {'gap':>7s} "
              f"{'size':>9s} {'%cand':>7s} {'agree':>7s}")
        for label, block in out_scores[sc]["headline"][str(args.primary_alpha)].items():
            r = block["coverage"]["real"]
            bi = {b: r["by_item_bucket"].get(b, {"coverage": float("nan")}) for b in ITEM_BUCKETS}
            print(f"{label:32s} {r['marginal']:9.3f} {bi['cold']['coverage']:7.3f} {bi['medium']['coverage']:7.3f} "
                  f"{bi['warm']['coverage']:7.3f} {r['worst_item_bucket_gap']:7.3f} {block['set_size']['mean']:9.1f} "
                  f"{100 * block['set_size']['mean_frac_of_candidates']:6.1f}% {block['label_inclusion_agreement']:7.4f}")
        print(f"--- {sc.upper()} alpha sweep: cold-bucket coverage / mean set size ---")
        for label in ["M1_standard", "M2_mondrian_item", "M5_mondrian_recency_selected", "M6_mondrian_window_selected"]:
            cells = []
            for alpha in args.alphas:
                b = out_scores[sc]["headline"][str(alpha)][label]
                cold = b['coverage']['real']['by_item_bucket'].get('cold', {'coverage': float('nan')})['coverage']
                cells.append(f"a={alpha}: {cold:.3f}"
                             f" / {b['set_size']['mean']:.0f}")
            print(f"{label:32s} " + "   ".join(cells))
    print(f"\nSaved to {args.out}  ({out['runtime_seconds']:.0f}s total)")


if __name__ == "__main__":
    main()
