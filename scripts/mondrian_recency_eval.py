"""
Mondrian combined with within-bucket recency weighting (M5/M6).
Tests whether Mondrian's residual item-side undercoverage is partly
intra-bucket temporal drift that a flat Mondrian threshold cannot see
(see coldstart.mondrian_recency).

Run once per dataset (item axis only):

    python scripts/mondrian_recency_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out-dir results/movielens \
        --half-life-frac 0.2 \
        --alpha 0.1 --device auto

    python scripts/mondrian_recency_eval.py \
        --data-dir data/processed/amazon_video_games \
        --checkpoint-dir checkpoints/amazon_video_games \
        --out-dir results/amazon_video_games \
        --half-life-frac 0.2 \
        --alpha 0.1 --device auto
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
    batched_nonconformity_scores,
    calibrate_threshold,
    coverage,
    predicted_set_sizes,
)
from coldstart.mondrian import mondrian_thresholds_for_rows  # noqa: E402
from coldstart.mondrian_recency import mondrian_recency_weighted_calibrate  # noqa: E402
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
        mask = buckets == b
        n = int(mask.sum())
        out[str(b)] = {"n": n, "coverage": float(covered[mask].mean()) if n > 0 else None}
    return out


def bucketed_set_size(sizes: np.ndarray, buckets: np.ndarray) -> dict:
    out = {}
    for b in pd.unique(buckets):
        mask = buckets == b
        n = int(mask.sum())
        out[str(b)] = {"n": n, "avg_set_size": float(sizes[mask].mean()) if n > 0 else None}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--group-by", default="item_coldness_bucket",
        choices=["item_coldness_bucket", "user_coldness_bucket"],
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--half-life-frac", type=float, required=True,
        help="fraction of EACH bucket's own calib window (by within-bucket rank) "
             "at which weight decays to 0.5 -- see coldstart.mondrian_recency docstring",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--maxlen", type=int, default=None)
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--set-size-batch-size", type=int, default=128)
    parser.add_argument("--set-size-sample", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.checkpoint_dir)

    print("Loading processed data...")
    train_df = pd.read_parquet(data_dir / "train.parquet")
    calib_df = pd.read_parquet(data_dir / "calib.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")
    for col in ["user_coldness_bucket", "item_coldness_bucket"]:
        if test_df[col].isna().any() or calib_df[col].isna().any():
            raise ValueError(
                f"NaN found in {col} -- re-run the prepare script for this dataset."
            )

    print("Loading checkpoint...")
    with open(ckpt_dir / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    with open(ckpt_dir / "config.json") as f:
        cfg = json.load(f)
    maxlen = args.maxlen or cfg["maxlen"]

    model = SASRec(
        num_items=cfg["num_items"], maxlen=maxlen, d_model=cfg["d_model"],
        num_blocks=cfg["num_blocks"], num_heads=cfg["num_heads"], dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location=device))
    model.eval()

    print("Building calib/test eval instances (single chronological pass over the full dataset)...")
    t0 = time.time()
    calib_inst, test_inst = build_calib_and_test_instances(
        train_df, calib_df, test_df, vocab, maxlen=maxlen
    )
    print(f"  calib: {len(calib_inst):,}  test: {len(test_inst):,}  ({time.time() - t0:.1f}s)")

    calib_groups = getattr(calib_inst, args.group_by)
    test_groups = getattr(test_inst, args.group_by)

    print("Scoring calibration set...")
    t0 = time.time()
    calib_scores = batched_nonconformity_scores(
        model, calib_inst.hist_matrix, calib_inst.target_idx, device, args.score_batch_size
    )

    calib_is_unk = calib_inst.target_idx.numpy() == UNK_ID
    calib_real_mask = ~calib_is_unk

    q_hat_by_group = mondrian_recency_weighted_calibrate(
        calib_scores[calib_real_mask], calib_groups[calib_real_mask],
        calib_inst.timestamp[calib_real_mask], args.half_life_frac, args.alpha,
    )
    print(f"  q_hat per group (--group-by {args.group_by}, half_life_frac={args.half_life_frac}, "
          f"real-target calib rows only, recency-weighted within each group):")
    for group, entry in sorted(q_hat_by_group.items()):
        ess_pct = 100 * entry["effective_sample_size"] / max(entry["n_calib"], 1)
        print(f"    {group}: q_hat={entry['q_hat']:.4f}  n_calib={entry['n_calib']:,}  "
              f"effective_sample_size={entry['effective_sample_size']:,.0f} ({ess_pct:.1f}%)")

    q_hat_unk = calibrate_threshold(calib_scores[calib_is_unk], args.alpha)
    print(f"  UNK-target rows (pooled, not stratified, not recency-weighted -- same as Mondrian): "
          f"q_hat={q_hat_unk:.4f}  n_calib={int(calib_is_unk.sum()):,}")
    print(f"  ({time.time() - t0:.1f}s)")

    print("Scoring test set...")
    t0 = time.time()
    test_scores = batched_nonconformity_scores(
        model, test_inst.hist_matrix, test_inst.target_idx, device, args.score_batch_size
    )
    test_is_unk = test_inst.target_idx.numpy() == UNK_ID
    test_thresholds = np.empty(len(test_inst), dtype=np.float64)
    test_thresholds[~test_is_unk] = mondrian_thresholds_for_rows(
        test_groups[~test_is_unk], q_hat_by_group
    )
    test_thresholds[test_is_unk] = q_hat_unk
    covered = coverage(test_scores, test_thresholds)
    print(f"  ({time.time() - t0:.1f}s)")

    print("Computing prediction set sizes...")
    t0 = time.time()
    n_test = len(test_inst)
    sample_n = args.set_size_sample if args.set_size_sample > 0 else n_test
    if sample_n < n_test:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(n_test, size=sample_n, replace=False)
        hist_for_sizes = test_inst.hist_matrix[idx]
        thresholds_for_sizes = test_thresholds[idx]
        user_buckets_for_sizes = test_inst.user_coldness_bucket[idx]
        item_buckets_for_sizes = test_inst.item_coldness_bucket[idx]
    else:
        hist_for_sizes = test_inst.hist_matrix
        thresholds_for_sizes = test_thresholds
        user_buckets_for_sizes = test_inst.user_coldness_bucket
        item_buckets_for_sizes = test_inst.item_coldness_bucket

    sizes = predicted_set_sizes(model, hist_for_sizes, thresholds_for_sizes, device, args.set_size_batch_size)
    print(f"  evaluated on {len(sizes):,} sampled rows  ({time.time() - t0:.1f}s)")

    results = {
        "alpha": args.alpha,
        "group_by": args.group_by,
        "half_life_frac": args.half_life_frac,
        "q_hat_by_group": q_hat_by_group,
        "q_hat_unk_target_pooled": q_hat_unk,
        "n_calib": len(calib_inst),
        "n_test": len(test_inst),
        "marginal_coverage": float(covered.mean()),
        "target_coverage": 1 - args.alpha,
        "coverage_by_user_coldness_bucket": bucketed_coverage(covered, test_inst.user_coldness_bucket),
        "coverage_by_item_coldness_bucket": bucketed_coverage(covered, test_inst.item_coldness_bucket),
        "avg_set_size_overall": float(sizes.mean()),
        "set_size_sample_n": len(sizes),
        "avg_set_size_by_user_coldness_bucket": bucketed_set_size(sizes, user_buckets_for_sizes),
        "avg_set_size_by_item_coldness_bucket": bucketed_set_size(sizes, item_buckets_for_sizes),
    }

    is_unk_target = test_is_unk
    n_unk_target = int(is_unk_target.sum())
    results["n_unk_target_rows"] = n_unk_target
    results["frac_unk_target_rows"] = n_unk_target / len(test_inst)

    real_mask = ~is_unk_target
    results["real_target_only"] = {
        "n": int(real_mask.sum()),
        "marginal_coverage": float(covered[real_mask].mean()) if real_mask.any() else None,
        "coverage_by_user_coldness_bucket": bucketed_coverage(
            covered[real_mask], test_inst.user_coldness_bucket[real_mask]
        ),
        "coverage_by_item_coldness_bucket": bucketed_coverage(
            covered[real_mask], test_inst.item_coldness_bucket[real_mask]
        ),
    }
    results["unk_target_only"] = {
        "n": n_unk_target,
        "marginal_coverage": float(covered[is_unk_target].mean()) if is_unk_target.any() else None,
        "coverage_by_user_coldness_bucket": bucketed_coverage(
            covered[is_unk_target], test_inst.user_coldness_bucket[is_unk_target]
        ),
        "note": "caveated: scored via UNK's single shared embedding -- see coldstart.conformal docstring",
    }

    axis_short = "item" if args.group_by == "item_coldness_bucket" else "user"
    out_path = out_dir / f"mondrian_recency_results_by_{axis_short}_hl{args.half_life_frac}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== RESULTS (Mondrian + within-bucket recency, grouped by {args.group_by}, "
          f"half_life_frac={args.half_life_frac}) ===")
    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
