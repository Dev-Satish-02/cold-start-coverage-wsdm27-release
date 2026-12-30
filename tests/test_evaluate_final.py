"""
Direct tests of evaluate_final.py's handling of a bucket with no
real-label calibration data (threshold must be +inf: include every
candidate of that bucket, the only valid choice without data), plus a
check that the missing-bucket report catches it. Loaded by file path,
since scripts/ is not a package.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_final.py"
_spec = importlib.util.spec_from_file_location("evaluate_final", _PATH)
ef = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ef)


def _item_spec(q_real):
    return {"name": "M2_test@a0.1", "kind": "item_bucket", "q_real": q_real, "q_unk": 0.5}


def test_label_thresholds_missing_bucket_is_inf():
    spec = _item_spec({"medium": 0.9, "warm": 0.8})  # no "cold"
    item_b = np.array(["cold", "medium", "warm", "zero_shot"], dtype=object)
    unk = np.array([False, False, False, True])
    thr = ef.label_thresholds(spec, None, item_b, None, unk)
    assert np.isinf(thr[0]) and thr[1] == 0.9 and thr[2] == 0.8 and thr[3] == 0.5


def test_candidate_thresholds_missing_bucket_is_inf():
    spec = _item_spec({"medium": 0.9, "warm": 0.8})
    counts = torch.tensor([[0, 0, 1, 50, 500]], dtype=torch.float64)  # PAD, UNK, cold, medium, warm
    inner = torch.tensor([10.0, 100.0], dtype=torch.float64)
    thr = ef.candidate_thresholds(spec, counts, np.array(["warm"], dtype=object), 5, torch.device("cpu"),
                                  inner, inner, 3)
    assert thr[0, 0] == float("-inf")      # PAD never included
    assert thr[0, 1] == 0.5                # UNK uses its own threshold
    assert torch.isinf(thr[0, 2]) and thr[0, 2] > 0
    assert thr[0, 3] == 0.9 and thr[0, 4] == 0.8


def test_validation_deviation_handles_missing_bucket():
    q = {"medium": 0.5, "warm": 0.5}
    s_val = np.array([0.99, 0.2, 0.9])
    b_val = np.array(["cold", "medium", "warm"], dtype=object)
    dev, by = ef._val_dev(q, s_val, b_val, 0.1)
    assert by["cold"]["coverage"] == 1.0  # +inf threshold covers everything
    assert by["warm"]["coverage"] == 0.0


def _stub_calibrator(best_param):
    """Calibrator whose threshold covers exactly 90% of validation scores
    only at `best_param`; every other value covers far less."""
    def cal(s, b, t, p, a):
        q = 0.9 if p == best_param else 0.1
        return {"cold": q, "medium": q, "warm": q}
    return cal


def _stub_fit_val():
    rng = np.random.default_rng(0)
    s_val = rng.uniform(0, 1, 3000)
    b_val = np.array(["cold", "medium", "warm"] * 1000, dtype=object)
    fit = {"s": s_val, "b": b_val, "t": np.arange(3000.0)}
    val = {"s": s_val, "b": b_val}
    return fit, val


def test_select_param_never_picks_an_ineligible_value():
    fit, val = _stub_fit_val()
    grid = [0.002, 0.01, 0.1]
    # 0.002 scores best on validation, but the floor makes it ineligible
    out = ef.select_param(_stub_calibrator(0.002), grid, fit, val, 0.1, eligible=[0.01, 0.1])
    assert out["selected"] in (0.01, 0.1)
    assert out["excluded_by_min_effective_n"] == [0.002]
    assert out["per_param"]["0.002"]["eligible"] is False
    assert out["per_param"]["0.002"]["max_abs_dev"] < out["per_param"]["0.1"]["max_abs_dev"]  # still reported


def test_select_param_without_eligible_values_falls_back_to_mildest():
    fit, val = _stub_fit_val()
    out = ef.select_param(_stub_calibrator(0.002), [0.002, 0.01, 0.1], fit, val, 0.1, eligible=[])
    assert out["selected"] == 0.1
    assert out["no_value_met_floor"] is True


def test_select_param_unrestricted_matches_previous_behaviour():
    fit, val = _stub_fit_val()
    out = ef.select_param(_stub_calibrator(0.01), [0.002, 0.01, 0.1], fit, val, 0.1)
    assert out["selected"] == 0.01
    assert out["excluded_by_min_effective_n"] == []


def test_select_m6_window_matches_manual_pipeline():
    rng = np.random.default_rng(7)
    n = 30000
    c_ts = np.sort(rng.uniform(0, 1e6, n))
    c_ib = rng.choice(["cold", "medium", "warm"], n).astype(object)
    c_real = rng.random(n) < 0.85
    drift = (c_ts / c_ts.max()) * 0.2
    cs = np.clip(rng.beta(2, 5, n) + drift * (c_ib == "cold"), 0, 1)
    grid = [0.002, 0.01, 0.05, 0.2]

    w, sel, q6, kept = ef.select_m6_window(cs, c_real, c_ib, c_ts, grid, 0.1, 1000)

    cut = np.quantile(c_ts, 0.8)
    fm, vm = c_real & (c_ts < cut), c_real & (c_ts >= cut)
    n_b = {b: int((c_real & (c_ib == b)).sum()) for b in ["cold", "medium", "warm"]}
    eligible = [g for g in grid if min(max(1, int(np.ceil(g * n_b[b]))) for b in n_b) >= 1000]
    manual = ef.select_param(ef.cal_m6, grid, {"s": cs[fm], "b": c_ib[fm], "t": c_ts[fm]},
                             {"s": cs[vm], "b": c_ib[vm]}, 0.1, eligible)
    assert w == manual["selected"]
    # ~8,500 real rows per bucket: windows keeping < 1,000 (0.002 -> 17, 0.01 -> 85, 0.05 -> 425) are excluded
    assert eligible == [0.2]
    assert sel["excluded_by_min_effective_n"] == [g for g in grid if g not in eligible]
    assert q6 == ef.cal_m6(cs[c_real], c_ib[c_real], c_ts[c_real], w, 0.1)
    assert all(kept[b] == max(1, int(np.ceil(w * n_b[b]))) for b in n_b)
