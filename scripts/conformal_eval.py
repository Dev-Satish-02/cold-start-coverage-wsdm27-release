"""
Split conformal calibration and per-bucket coverage evaluation.

Reads the processed train/calib/test parquet files (with coldness
buckets) and the trained checkpoint (frozen SASRec + vocab),
calibrates a STANDARD (non-Mondrian, non-weighted) split-conformal
threshold on calib_df, and reports:
  - overall (marginal) coverage on test_df -- should land close to the
    nominal 1 - alpha
  - coverage broken down by user_coldness_bucket and item_coldness_bucket
    separately, which shows whether the marginal number hides
    undercoverage on the cold/zero_shot buckets
  - the same breakdown split into rows whose true target is
    a real (train-vocab) item vs rows whose target is UNK_ID (a
    genuinely novel item the base model never trained on -- see
    coldstart.conformal's module docstring). Any row in ANY bucket
    whose target is UNK gets scored using UNK's single shared
    embedding, so mixing these into the main per-bucket numbers adds
    noise unrelated to that bucket's own coldness -- e.g. some
    "item_coldness_bucket == cold" rows still have a real, differently-
    trained item as their target, while others (a small fraction) have
    UNK. Splitting this out makes the primary (real-target) numbers
    the clean, reproducible signal, and isolates the UNK-target numbers
    (which include but are not limited to item_coldness_bucket ==
    "zero_shot" -- an item can be OOV to the train vocab yet still have
    item_coldness > 0, if its very first appearance postdates the
    train/calib cutoff) as a secondary result.
    NOTE: q_hat itself is still calibrated on the FULL calib set
    (real-target and UNK-target rows together) -- that single global
    threshold, applied uniformly, is exactly what "standard" (non-
    Mondrian) conformal means; only the REPORTING is split here, not
    the calibration. A separate threshold per subgroup is the Mondrian method
    (mondrian_eval.py), not this baseline.
  - average prediction set size, overall and per bucket (computed on a
    bounded random subsample for speed -- see --set-size-sample)
This is the standard split-conformal baseline (M1); the Mondrian and
weighted variants are in their own scripts.

Run:
    python scripts/conformal_eval.py \
        --data-dir data/processed/movielens \
        --checkpoint-dir checkpoints/movielens \
        --out-dir results/movielens \
        --alpha 0.1 --device auto

    python scripts/conformal_eval.py \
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
    parser.add_argument("--alpha", type=float, default=0.1, help="miscoverage rate; 0.1 = target 90% coverage")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--maxlen", type=int, default=None, help="defaults to the checkpoint's config value")
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--set-size-batch-size", type=int, default=128)
    parser.add_argument(
        "--set-size-sample", type=int, default=50_000,
        help="subsample size for the (more expensive) set-size metric; pass 0 to use the full test set",
    )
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
    q_hat = calibrate_threshold(calib_scores, args.alpha)
    print(f"  q_hat = {q_hat:.4f}  (target coverage = {1 - args.alpha:.2f})  ({time.time() - t0:.1f}s)")

    print("Scoring test set...")
    t0 = time.time()
    test_scores = batched_nonconformity_scores(
        model, test_inst.hist_matrix, test_inst.target_idx, device, args.score_batch_size
    )
    covered = coverage(test_scores, q_hat)
    print(f"  ({time.time() - t0:.1f}s)")

    print("Computing prediction set sizes...")
    t0 = time.time()
    n_test = len(test_inst)
    sample_n = args.set_size_sample if args.set_size_sample > 0 else n_test
    if sample_n < n_test:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(n_test, size=sample_n, replace=False)
        hist_for_sizes = test_inst.hist_matrix[idx]
        user_buckets_for_sizes = test_inst.user_coldness_bucket[idx]
        item_buckets_for_sizes = test_inst.item_coldness_bucket[idx]
    else:
        hist_for_sizes = test_inst.hist_matrix
        user_buckets_for_sizes = test_inst.user_coldness_bucket
        item_buckets_for_sizes = test_inst.item_coldness_bucket

    sizes = predicted_set_sizes(model, hist_for_sizes, q_hat, device, args.set_size_batch_size)
    print(f"  evaluated on {len(sizes):,} sampled rows  ({time.time() - t0:.1f}s)")

    results = {
        "alpha": args.alpha,
        "q_hat": q_hat,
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

    # Split reporting (NOT calibration -- q_hat above stays global) into
    # rows with a real train-vocab target vs rows whose target is UNK_ID.
    # See module docstring: the latter is a strict superset of
    # item_coldness_bucket == "zero_shot". Isolating it makes the
    # "real_target" numbers independent of how UNK is scored.
    is_unk_target = test_inst.target_idx.numpy() == UNK_ID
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
        "note": "caveated: all these rows are scored via UNK's single shared "
                "embedding, so this reflects UNK's calibration, not "
                "differentiated per-item behavior -- see coldstart.conformal docstring",
    }

    with open(out_dir / "standard_conformal_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== RESULTS (standard split conformal) ===")
    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_dir / 'standard_conformal_results.json'}")


if __name__ == "__main__":
    main()