"""
Sensitivity of the main result (M1 undercovers cold items, M6 closes the
gap) to how coldness buckets are defined. The main results use terciles
of each dataset's own calibration distribution, so MovieLens' cold
tercile reaches 2,316 prior interactions and Amazon's only 61. This
script repeats the comparison under two other definitions, applied
identically to both datasets: quintiles, and absolute thresholds that do
not depend on the catalog.

Only coverage is compared here. Exact set sizes are computed by
scripts/evaluate_final.py for the tercile definition.

Run once per checkpoint:

    python scripts/bucket_sensitivity_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/bucket_sensitivity_seed0.json --device auto

    python scripts/bucket_sensitivity_eval.py \
        --data-dir data/processed/amazon_video_games \
        --checkpoint-dir checkpoints/amazon_video_games \
        --out results/amazon_video_games/bucket_sensitivity_seed0.json --device auto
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

from coldstart.bucket_defs import absolute_edges, labels_from_edges, quintile_edges  # noqa: E402
import evaluate_final as ef  # noqa: E402  (the paper's own M6 selection, for the tercile cross-check)
from coldstart.conformal import calibrate_threshold, coverage  # noqa: E402
from coldstart.set_size import batched_aps_exact  # noqa: E402
from coldstart.mondrian import mondrian_calibrate, mondrian_thresholds_for_rows  # noqa: E402
from coldstart.mondrian_recency import mondrian_recent_window_calibrate  # noqa: E402
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import SASRec, UNK_ID  # noqa: E402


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


def bucketed_coverage(covered: np.ndarray, buckets: np.ndarray) -> dict:
    out = {}
    for b in pd.unique(buckets):
        m = buckets == b
        n = int(m.sum())
        if n > 0:
            out[str(b)] = {"n": n, "coverage": float(covered[m].mean())}
    return out


def worst_gap(by_bucket: dict, real_names: list, alpha: float) -> float:
    covs = [v["coverage"] for k, v in by_bucket.items() if k in real_names]
    return (1 - alpha) - min(covs) if covs else float("nan")


def select_window(cs, labels, ts, c_real, cut, alpha, grid, bucket_names, min_effective_n):
    """
    evaluate_final.select_m6_window's rule, generalized to any bucket
    definition: fit on real-label calibration rows before `cut` (the 80%
    time quantile of ALL calibration instances), score each window by
    the largest |bucket coverage - (1 - alpha)| on the rows after it, a
    bucket with no fitted threshold counting as +inf (as in
    evaluate_final._val_dev), only windows keeping >= min_effective_n
    examples in every bucket eligible, ties to the larger window.
    For the tercile definition main() asserts this reproduces
    evaluate_final exactly.
    """
    fit, val = c_real & (ts < cut), c_real & (ts >= cut)
    n_b = {b: int((c_real & (labels == b)).sum()) for b in bucket_names}
    eligible = [w for w in grid if min(max(1, int(np.ceil(w * n_b[b]))) for b in bucket_names) >= min_effective_n]
    pool = eligible if eligible else [max(grid)]

    def dev(window):
        qb = mondrian_recent_window_calibrate(cs[fit], labels[fit], ts[fit], window, alpha)
        q = {k: v["q_hat"] for k, v in qb.items()}
        devs = []
        for name in bucket_names:
            m = labels[val] == name
            if m.sum() == 0:
                continue
            devs.append(abs((cs[val][m] <= q.get(name, np.inf)).mean() - (1 - alpha)))
        return max(devs)

    return min(sorted(pool, reverse=True), key=dev)


def run_one_definition(name, edges, bucket_names, cs, tsc, c_ib_raw, t_ib_raw, c_real, t_real, c_ts, alpha,
                       grid, min_effective_n):
    c_lab = labels_from_edges(c_ib_raw, edges, bucket_names)
    t_lab = labels_from_edges(t_ib_raw, edges, bucket_names)
    real_names = list(bucket_names)  # zero_shot excluded from "real" gap by convention (as in the main results)

    # M1: standard split CP (bucket-independent, but recomputed here for a self-contained result)
    q1 = calibrate_threshold(cs, alpha)
    cov1 = coverage(tsc, q1)
    by1 = bucketed_coverage(cov1[t_real], t_lab[t_real])

    # M2: plain Mondrian on the new buckets (real-target calib rows only, per the main methodology)
    q2 = {k: v["q_hat"] for k, v in mondrian_calibrate(cs[c_real], c_lab[c_real], alpha).items()}
    q_unk = calibrate_threshold(cs[~c_real], alpha)
    thr2 = np.where(t_real, pd.Series(t_lab).map(q2).to_numpy(dtype=np.float64), q_unk)
    cov2 = coverage(tsc, thr2)
    by2 = bucketed_coverage(cov2[t_real], t_lab[t_real])

    # M6: Mondrian + recent window, window re-selected on THIS bucket definition's own validation slice
    window = select_window(cs, c_lab, c_ts, c_real, np.quantile(c_ts, 0.8), alpha, grid, bucket_names,
                           min_effective_n)
    q6 = {k: v["q_hat"] for k, v in
          mondrian_recent_window_calibrate(cs[c_real], c_lab[c_real], c_ts[c_real], window, alpha).items()}
    thr6 = np.where(t_real, pd.Series(t_lab).map(q6).to_numpy(dtype=np.float64), q_unk)
    cov6 = coverage(tsc, thr6)
    by6 = bucketed_coverage(cov6[t_real], t_lab[t_real])

    return {
        "definition": name,
        "edges": [float(e) for e in edges],
        "bucket_names": bucket_names,
        "M1_standard": {"marginal": float(cov1[t_real].mean()), "by_bucket": by1,
                        "gap": worst_gap(by1, real_names, alpha)},
        "M2_mondrian": {"marginal": float(cov2[t_real].mean()), "by_bucket": by2,
                        "gap": worst_gap(by2, real_names, alpha)},
        "M6_mondrian_window": {"marginal": float(cov6[t_real].mean()), "by_bucket": by6,
                               "gap": worst_gap(by6, real_names, alpha), "selected_window": window},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--window-grid", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=512)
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
    model = SASRec(num_items=cfg["num_items"], maxlen=cfg["maxlen"], d_model=cfg["d_model"],
                   num_blocks=cfg["num_blocks"], num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    model.eval()

    print("Building calib/test instances and scoring (shared across all bucket definitions)...")
    t0 = time.time()
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    tsc = batched_aps_exact(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)
    c_real = calib.target_idx.numpy() != UNK_ID
    t_real = test.target_idx.numpy() != UNK_ID
    c_ts = calib.timestamp.astype(np.float64)
    print(f"  ({time.time() - t0:.1f}s)")

    definitions = [
        ("tercile", "coldstart.splits' own edges, for reference", None, ["cold", "medium", "warm"]),
        ("quintile", "same relative idea, finer granularity", quintile_edges(calib.item_coldness),
         ["q1", "q2", "q3", "q4", "q5"]),
        ("absolute", "fixed thresholds, identical across datasets", absolute_edges(),
         ["cold", "medium", "warm"]),
    ]

    results = []
    for name, desc, edges, names in definitions:
        print(f"\nRunning definition '{name}' ({desc})...")
        if edges is None:
            nz = calib.item_coldness[calib.item_coldness > 0]
            edges = np.quantile(nz, [0, 1 / 3, 2 / 3, 1])
            edges[0], edges[-1] = 0, np.inf
            edges = np.unique(edges)
        out = run_one_definition(name, edges, names, cs, tsc, calib.item_coldness, test.item_coldness,
                                 c_real, t_real, c_ts, args.alpha, args.window_grid, args.min_effective_n)
        if name == "tercile":
            # the tercile row must be the paper's own M6, not a near-copy of it
            w_ref, _, q_ref, _ = ef.select_m6_window(cs, c_real, calib.item_coldness_bucket, c_ts,
                                                     args.window_grid, args.alpha, args.min_effective_n)
            if out["M6_mondrian_window"]["selected_window"] != w_ref:
                raise AssertionError(f"tercile window {out['M6_mondrian_window']['selected_window']} != "
                                     f"evaluate_final's {w_ref}")
            out["M6_mondrian_window"]["matches_evaluate_final"] = True
        results.append(out)
        for m in ("M1_standard", "M2_mondrian", "M6_mondrian_window"):
            r = out[m]
            print(f"  {m:20s} marginal={r['marginal']:.3f}  gap={r['gap']:.3f}  "
                  f"by_bucket={{k: round(v['coverage'],3) for k,v in r['by_bucket'].items()}}"
                  .replace("{k: round(v['coverage'],3) for k,v in r['by_bucket'].items()}",
                           str({k: round(v['coverage'], 3) for k, v in r['by_bucket'].items()})))

    out = {"alpha": args.alpha, "definitions": results, "runtime_seconds": time.time() - t_start}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
