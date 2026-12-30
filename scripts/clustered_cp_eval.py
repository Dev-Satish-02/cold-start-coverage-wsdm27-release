"""
Clustered conformal prediction (coldstart.clustered_cp, adapted from Ding et
al. 2023) as a baseline alongside M1/M2/M6: does clustering items by the
MODEL's own rarity behavior, instead of by coldness, also close the
item-coldness gap -- and if so, at what set-size/coverage tradeoff compared to
M6?

n_clusters is selected on the same validation slice as M4-M6's
tau/omega (first 80% of the calibration window to fit, last 20% to
select), choosing the value with the smallest maximum coldness-bucket
coverage deviation from target. The buckets are the same ones used for
M1/M2/M6, although clustering itself never uses coldness.

Run once per checkpoint:

    python scripts/clustered_cp_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out results/movielens/clustered_cp_seed0.json --device auto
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

from coldstart.clustered_cp import (  # noqa: E402
    RARE_CLUSTER,
    assign_item_clusters,
    clustered_calibrate,
    clustered_thresholds_for_rows,
    compute_item_profiles,
)
from coldstart.conformal import calibrate_threshold, coverage  # noqa: E402
from coldstart.set_size import batched_aps_exact  # noqa: E402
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


def worst_gap(by_bucket: dict, alpha: float) -> float:
    covs = [v["coverage"] for k, v in by_bucket.items() if k != "zero_shot"]
    return (1 - alpha) - min(covs) if covs else float("nan")


def item_idx_from_target(target_idx: torch.Tensor) -> np.ndarray:
    return target_idx.numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n-clusters-grid", type=int, nargs="+", default=[5, 10, 20, 50, 100])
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

    print("Building calib/test instances and scoring...")
    calib, test = build_calib_and_test_instances(train_df, calib_df, test_df, vocab, maxlen=cfg["maxlen"])
    cs = batched_aps_exact(model, calib.hist_matrix, calib.target_idx, device, args.score_batch_size)
    tsc = batched_aps_exact(model, test.hist_matrix, test.target_idx, device, args.score_batch_size)
    c_real = calib.target_idx.numpy() != UNK_ID
    t_real = test.target_idx.numpy() != UNK_ID
    c_ts = calib.timestamp.astype(np.float64)
    c_ib, t_ib = calib.item_coldness_bucket, test.item_coldness_bucket
    c_items = item_idx_from_target(calib.target_idx)
    t_items = item_idx_from_target(test.target_idx)
    q_unk = calibrate_threshold(cs[~c_real], args.alpha)

    print("Selecting n_clusters on the calibration-window validation slice...")
    cut = np.quantile(c_ts, 0.8)  # same validation split as scripts/evaluate_final.py
    fit_mask, val_mask = c_real & (c_ts < cut), c_real & (c_ts >= cut)

    def dev_of(n_clusters):
        profiles = compute_item_profiles(cs[fit_mask], c_items[fit_mask])
        cluster_map = assign_item_clusters(profiles, n_clusters)
        q_by_cluster = clustered_calibrate(cs[fit_mask], c_items[fit_mask], cluster_map, args.alpha)
        val_clusters_present = set(cluster_map.get(int(i), RARE_CLUSTER) for i in c_items[val_mask])
        if not val_clusters_present.issubset(q_by_cluster.keys()):
            missing = val_clusters_present - set(q_by_cluster.keys())
            for c in missing:
                q_by_cluster[c] = {"q_hat": calibrate_threshold(cs[fit_mask], args.alpha), "n_calib": 0}
        thr_val = clustered_thresholds_for_rows(c_items[val_mask], cluster_map, q_by_cluster)
        covered_val = cs[val_mask] <= thr_val
        by_bucket = bucketed_coverage(covered_val, c_ib[val_mask])
        return worst_gap(by_bucket, args.alpha)

    devs = {k: dev_of(k) for k in args.n_clusters_grid}
    for k, d in sorted(devs.items()):
        print(f"    n_clusters={k}: worst coldness-bucket deviation on val = {d:.4f}")
    selected_k = min(sorted(args.n_clusters_grid, reverse=True), key=lambda k: devs[k])
    print(f"  selected n_clusters = {selected_k}")

    print("Fitting profiles and calibrating on the FULL calibration window...")
    profiles = compute_item_profiles(cs[c_real], c_items[c_real])
    cluster_map = assign_item_clusters(profiles, selected_k)
    q_by_cluster = clustered_calibrate(cs[c_real], c_items[c_real], cluster_map, args.alpha)
    if RARE_CLUSTER not in q_by_cluster:
        # No real-target calib row ever mapped to RARE_CLUSTER (every item
        # that appeared as a calib target also got a profile), so nothing
        # calibrated it -- but a test item that NEVER appeared as a calib
        # target at all (genuinely novel, distinct from the UNK-vocabulary
        # case already handled separately) still routes here and needs a
        # threshold. Same conservative fallback used during n_clusters
        # selection: the pooled threshold over all real calib scores.
        q_by_cluster[RARE_CLUSTER] = {"q_hat": calibrate_threshold(cs[c_real], args.alpha), "n_calib": 0}
    print(f"  {len(profiles):,} items with a calibration profile, grouped into "
          f"{len(set(cluster_map.values())):,} non-empty clusters "
          f"(+ RARE_CLUSTER n_calib={q_by_cluster.get(RARE_CLUSTER, {}).get('n_calib', 0):,} "
          f"for items with no profile)")

    print("Scoring test set...")
    thr_test = np.empty(len(test), dtype=np.float64)
    thr_test[t_real] = clustered_thresholds_for_rows(t_items[t_real], cluster_map, q_by_cluster)
    thr_test[~t_real] = q_unk
    covered = coverage(tsc, thr_test)

    by_item = bucketed_coverage(covered[t_real], t_ib[t_real])
    result = {
        "alpha": args.alpha,
        "n_clusters_grid": args.n_clusters_grid,
        "selected_n_clusters": selected_k,
        "validation_deviations": devs,
        "n_items_with_profile": len(profiles),
        "n_nonempty_clusters": len(set(cluster_map.values())),
        "n_real_calib_rare_cluster": q_by_cluster.get(RARE_CLUSTER, {}).get("n_calib", 0),
        "marginal_coverage": float(covered.mean()),
        "real_target_only": {
            "n": int(t_real.sum()),
            "marginal": float(covered[t_real].mean()),
            "by_item_coldness_bucket": by_item,
            "worst_item_bucket_gap": worst_gap(by_item, args.alpha),
        },
        "unk_target_only": {
            "n": int((~t_real).sum()),
            "marginal": float(covered[~t_real].mean()) if (~t_real).any() else None,
        },
        "runtime_seconds": time.time() - t_start,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== CLUSTERED CP RESULTS ===")
    print(json.dumps(result, indent=2))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
