"""
Weighted conformal calibration and coverage evaluation. Targets the
item-side undercoverage that Mondrian-by-item-bucket does not fully
close (item `warm` bucket).

Reweights real-target calibration rows by the estimated density ratio
of item_coldness (a continuous, still-drifting covariate, unlike
Mondrian's frozen bucket label) between the calib and test windows.
UNK-target rows get their own pooled, unweighted threshold, as in the
other scripts.

The covariate is always item_coldness (static bucketing does not fully
fix this axis; the user side is handled well by Mondrian):

    python scripts/weighted_conformal_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out-dir results/movielens \
        --alpha 0.1 --device auto

    python scripts/weighted_conformal_eval.py \
        --data-dir data/processed/amazon_video_games \
        --checkpoint-dir checkpoints/amazon_video_games \
        --out-dir results/amazon_video_games \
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
from coldstart.model.eval_data import build_calib_and_test_instances  # noqa: E402
from coldstart.model.sasrec import SASRec, UNK_ID  # noqa: E402
from coldstart.weighted_conformal import (  # noqa: E402
    estimate_density_ratio_bins,
    weighted_calibrate_by_bin,
)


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
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--n-bins", type=int, default=20, help="quantile bins for the density-ratio estimate")
    parser.add_argument(
        "--clip-low", type=float, default=1.0,
        help="lower percentile for weight clipping (see coldstart.weighted_conformal)",
    )
    parser.add_argument("--clip-high", type=float, default=99.0, help="upper percentile for weight clipping")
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

    print("Scoring calibration set...")
    t0 = time.time()
    calib_scores = batched_nonconformity_scores(
        model, calib_inst.hist_matrix, calib_inst.target_idx, device, args.score_batch_size
    )

    # Same real-target/UNK-target split as the other scripts. Weighting is fit
    # on real-target rows only; UNK-target rows get their own pooled,
    # unweighted threshold (UNK is bucket/covariate-agnostic -- see
    # coldstart.conformal's module docstring).
    calib_is_unk = calib_inst.target_idx.numpy() == UNK_ID
    calib_real_mask = ~calib_is_unk
    test_is_unk = test_inst.target_idx.numpy() == UNK_ID
    test_real_mask = ~test_is_unk

    print(f"  fitting density ratio on item_coldness "
          f"(real-target calib n={int(calib_real_mask.sum()):,}, "
          f"real-target test n={int(test_real_mask.sum()):,})")
    bins = estimate_density_ratio_bins(
        calib_inst.item_coldness[calib_real_mask],
        test_inst.item_coldness[test_real_mask],
        n_bins=args.n_bins,
        clip_percentiles=(args.clip_low, args.clip_high),
    )
    print(f"  raw ratio range: [{bins.raw_ratio_per_bin.min():.3f}, {bins.raw_ratio_per_bin.max():.3f}]")
    print(f"  clipped ratio range: [{bins.clipped_ratio_per_bin.min():.3f}, {bins.clipped_ratio_per_bin.max():.3f}]")

    calib_weights = bins.clipped_ratio_per_bin[bins.calib_bin_idx]
    thresholds_per_test_bin = weighted_calibrate_by_bin(
        calib_scores[calib_real_mask], calib_weights,
        n_test_bins=len(bins.clipped_ratio_per_bin),
        ratio_per_bin=bins.clipped_ratio_per_bin, alpha=args.alpha,
    )
    n_infinite = np.isinf(thresholds_per_test_bin).sum()
    if n_infinite > 0:
        print(f"  NOTE: {n_infinite}/{len(thresholds_per_test_bin)} test bins got an "
              f"UNBOUNDED threshold (severe shift beyond what calib can cover for that bin)")

    q_hat_unk = calibrate_threshold(calib_scores[calib_is_unk], args.alpha)
    print(f"  UNK-target rows (pooled, not stratified): q_hat={q_hat_unk:.4f}  "
          f"n_calib={int(calib_is_unk.sum()):,}")
    print(f"  ({time.time() - t0:.1f}s)")

    print("Scoring test set...")
    t0 = time.time()
    test_scores = batched_nonconformity_scores(
        model, test_inst.hist_matrix, test_inst.target_idx, device, args.score_batch_size
    )
    test_thresholds = np.empty(len(test_inst), dtype=np.float64)
    test_real_bin_idx = np.empty(len(test_inst), dtype=np.int64)
    test_real_bin_idx[test_real_mask] = bins.test_bin_idx
    test_thresholds[test_real_mask] = thresholds_per_test_bin[test_real_bin_idx[test_real_mask]]
    test_thresholds[test_is_unk] = q_hat_unk
    covered = coverage(test_scores, test_thresholds)
    print(f"  ({time.time() - t0:.1f}s)")

    print("Computing prediction set sizes...")
    t0 = time.time()
    n_test = len(test_inst)
    finite_mask = np.isfinite(test_thresholds)
    n_test_finite = int(finite_mask.sum())
    sample_n = args.set_size_sample if args.set_size_sample > 0 else n_test_finite
    eligible_idx = np.where(finite_mask)[0]
    if sample_n < len(eligible_idx):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(eligible_idx, size=sample_n, replace=False)
    else:
        idx = eligible_idx
    hist_for_sizes = test_inst.hist_matrix[idx]
    thresholds_for_sizes = test_thresholds[idx]
    user_buckets_for_sizes = test_inst.user_coldness_bucket[idx]
    item_buckets_for_sizes = test_inst.item_coldness_bucket[idx]

    sizes = predicted_set_sizes(model, hist_for_sizes, thresholds_for_sizes, device, args.set_size_batch_size)
    n_skipped_infinite = n_test - n_test_finite
    print(f"  evaluated on {len(sizes):,} sampled rows "
          f"({n_skipped_infinite} rows skipped for having an unbounded threshold)  "
          f"({time.time() - t0:.1f}s)")

    results = {
        "alpha": args.alpha,
        "n_bins": args.n_bins,
        "clip_percentiles": [args.clip_low, args.clip_high],
        "raw_ratio_range": [float(bins.raw_ratio_per_bin.min()), float(bins.raw_ratio_per_bin.max())],
        "clipped_ratio_range": [float(bins.clipped_ratio_per_bin.min()), float(bins.clipped_ratio_per_bin.max())],
        "n_test_bins_with_infinite_threshold": int(n_infinite),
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

    n_unk_target = int(test_is_unk.sum())
    results["n_unk_target_rows"] = n_unk_target
    results["frac_unk_target_rows"] = n_unk_target / len(test_inst)
    results["real_target_only"] = {
        "n": int(test_real_mask.sum()),
        "marginal_coverage": float(covered[test_real_mask].mean()) if test_real_mask.any() else None,
        "coverage_by_user_coldness_bucket": bucketed_coverage(
            covered[test_real_mask], test_inst.user_coldness_bucket[test_real_mask]
        ),
        "coverage_by_item_coldness_bucket": bucketed_coverage(
            covered[test_real_mask], test_inst.item_coldness_bucket[test_real_mask]
        ),
    }
    results["unk_target_only"] = {
        "n": n_unk_target,
        "marginal_coverage": float(covered[test_is_unk].mean()) if test_is_unk.any() else None,
        "coverage_by_user_coldness_bucket": bucketed_coverage(
            covered[test_is_unk], test_inst.user_coldness_bucket[test_is_unk]
        ),
        "note": "caveated: scored via UNK's single shared embedding -- see coldstart.conformal docstring",
    }

    out_path = out_dir / "weighted_conformal_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== RESULTS (weighted conformal, item_coldness covariate) ===")
    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
