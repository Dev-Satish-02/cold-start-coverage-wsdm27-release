"""
User-clustered bootstrap confidence intervals for the main coverage numbers,
compared with naive (iid) binomial intervals. See coldstart.cluster_bootstrap's
module docstring for the method: within-user correlation makes the naive
interval too narrow.

Reruns M1, M2 (item), and M6 (selected window) with the SAME
methodology as scripts/evaluate_final.py, then reports both interval
types on marginal real-item coverage and on the item cold-bucket
coverage specifically.

Run once per checkpoint:

    python scripts/cluster_bootstrap_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/cluster_bootstrap_seed0.json --device auto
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

from coldstart.cluster_bootstrap import cluster_bootstrap_ci, naive_binomial_ci  # noqa: E402
import evaluate_final as ef  # noqa: E402  (M6 chosen by the paper's own code)
from coldstart.conformal import calibrate_threshold, coverage  # noqa: E402
from coldstart.set_size import batched_aps_exact  # noqa: E402
from coldstart.mondrian import mondrian_calibrate  # noqa: E402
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


def ci_to_dict(ci) -> dict:
    return {"point": ci.point_estimate, "ci_lower": ci.ci_lower, "ci_upper": ci.ci_upper,
            "width": ci.ci_upper - ci.ci_lower, "se": ci.se, "n_instances": ci.n_instances,
            "n_clusters": ci.n_clusters}


def report(name, covered, user_ids, n_boot, seed) -> dict:
    naive = naive_binomial_ci(covered)
    clustered = cluster_bootstrap_ci(covered, user_ids, n_boot=n_boot, seed=seed)
    print(f"  {name:24s} naive width={naive.ci_upper - naive.ci_lower:.4f}  "
          f"clustered width={clustered.ci_upper - clustered.ci_lower:.4f}  "
          f"ratio={((clustered.ci_upper - clustered.ci_lower) / (naive.ci_upper - naive.ci_lower)):.2f}x")
    return {"naive": ci_to_dict(naive), "clustered": ci_to_dict(clustered)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--window-grid", type=float, nargs="+",
                        default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--min-effective-n", type=float, default=1000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--score-batch-size", type=int, default=512)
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
    model = SASRec(num_items=cfg["num_items"], maxlen=cfg["maxlen"], d_model=cfg["d_model"],
                   num_blocks=cfg["num_blocks"], num_heads=cfg["num_heads"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    model.eval()

    print("Building calib/test instances and scoring...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    tsc = batched_aps_exact(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)
    c_real = calib.target_idx.numpy() != UNK_ID
    t_real = test.target_idx.numpy() != UNK_ID
    c_ts = calib.timestamp.astype(np.float64)
    c_ib, t_ib = calib.item_coldness_bucket, test.item_coldness_bucket
    q_unk = calibrate_threshold(cs[~c_real], args.alpha)

    print("Selecting M6's window with evaluate_final.py's own code...")
    selected_window, selection, q6, _ = ef.select_m6_window(cs, c_real, c_ib, c_ts, args.window_grid,
                                                            args.alpha, args.min_effective_n)
    print(f"  selected window = {selected_window}")

    print("Calibrating M1, M2 (item), M6 on the full calibration window...")
    q1 = calibrate_threshold(cs, args.alpha)
    q2 = {k: v["q_hat"] for k, v in mondrian_calibrate(cs[c_real], c_ib[c_real], args.alpha).items()}

    thr1 = np.full(len(test), q1)
    thr2 = np.where(t_real, pd.Series(t_ib).map(q2).to_numpy(dtype=np.float64), q_unk)
    thr6 = np.where(t_real, pd.Series(t_ib).map(q6).to_numpy(dtype=np.float64), q_unk)
    cov1, cov2, cov6 = coverage(tsc, thr1), coverage(tsc, thr2), coverage(tsc, thr6)

    print("\nComputing naive vs. user-clustered intervals (n_boot=" + str(args.n_boot) + ")...")
    out = {"alpha": args.alpha, "selected_window": selected_window, "n_boot": args.n_boot}

    print(" -- marginal, real-item labels --")
    out["marginal"] = {
        "M1_standard": report("M1_standard", cov1[t_real], test.user_id[t_real], args.n_boot, args.seed),
        "M2_mondrian_item": report("M2_mondrian_item", cov2[t_real], test.user_id[t_real], args.n_boot, args.seed),
        "M6_mondrian_window": report("M6_mondrian_window", cov6[t_real], test.user_id[t_real], args.n_boot, args.seed),
    }

    print(" -- item COLD bucket, real-item labels --")
    cold_mask = t_real & (t_ib == "cold")
    out["item_cold_bucket"] = {
        "M1_standard": report("M1_standard", cov1[cold_mask], test.user_id[cold_mask], args.n_boot, args.seed),
        "M2_mondrian_item": report("M2_mondrian_item", cov2[cold_mask], test.user_id[cold_mask], args.n_boot, args.seed),
        "M6_mondrian_window": report("M6_mondrian_window", cov6[cold_mask], test.user_id[cold_mask], args.n_boot, args.seed),
    }

    out["runtime_seconds"] = time.time() - t_start
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
