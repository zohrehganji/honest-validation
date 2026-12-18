"""Tests for honest-validation.

Run with pytest if available, or directly:
    PYTHONPATH=src python tests/test_core.py
"""
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from honest_validation import (Cohort, aggregate_patients, analyse, auc,
                               bootstrap_auc_ci, brier, calibration_bins,
                               calibration_intercept_slope, decision_curve,
                               leakage_check, load_csv, prevalence_adjusted,
                               render_html, threshold_metrics)
import numpy as np


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_auc_perfect_and_reversed():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_auc_ties():
    # All scores equal: AUC must be 0.5.
    assert auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    # One tie across classes counts as half.
    assert close(auc([0, 1, 1], [0.5, 0.5, 0.9]), 0.75)


def test_auc_known_value():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8, 0.4, 0.7]
    # Pairs: 0.8 beats all 3, 0.7 beats all 3, 0.4 beats 0.1/0.35 and
    # ties 0.4 -> 8.5 of 9.
    assert close(auc(y, s), 8.5 / 9)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 40)
    s = np.clip(np.concatenate([rng.normal(0.35, 0.15, 40),
                                rng.normal(0.65, 0.15, 40)]), 0, 1)
    lo, hi, n_valid = bootstrap_auc_ci(y, s, n_boot=500, seed=1)
    assert n_valid == 500
    assert 0.0 <= lo <= auc(y, s) <= hi <= 1.0


def test_brier():
    assert close(brier([0, 1], [0.0, 1.0]), 0.0)
    assert close(brier([0, 1], [0.5, 0.5]), 0.25)


def test_threshold_metrics():
    tm = threshold_metrics([0, 0, 1, 1], [0.1, 0.6, 0.7, 0.4], 0.5)
    assert (tm["tp"], tm["fp"], tm["tn"], tm["fn"]) == (1, 1, 1, 1)
    assert tm["sensitivity"] == 0.5 and tm["specificity"] == 0.5
    assert tm["ppv"] == 0.5 and tm["npv"] == 0.5


def test_prevalence_adjusted():
    ppv, npv = prevalence_adjusted(0.9, 0.9, 0.05)
    # 0.045 / (0.045 + 0.095) = 0.321...
    assert close(ppv, 0.045 / 0.14, 1e-9)
    assert npv > 0.99
    # Lower prevalence must lower PPV.
    ppv_low, _ = prevalence_adjusted(0.9, 0.9, 0.01)
    assert ppv_low < ppv


def test_calibration_bins_counts():
    bins = calibration_bins([0, 1, 1], [0.05, 0.15, 0.95], n_bins=10)
    assert sum(b["n"] for b in bins) == 3
    assert bins[0]["observed_rate"] == 0.0
    assert bins[9]["observed_rate"] == 1.0
    assert math.isnan(bins[5]["observed_rate"])  # empty bin stays visible


def test_calibration_intercept_slope_well_calibrated():
    rng = np.random.default_rng(3)
    s = rng.uniform(0.05, 0.95, 4000)
    y = (rng.uniform(size=4000) < s).astype(int)
    intercept, slope = calibration_intercept_slope(y, s)
    assert abs(intercept) < 0.25
    assert abs(slope - 1.0) < 0.25


def test_decision_curve_endpoints():
    curve = decision_curve([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert len(curve) == 99
    assert curve[0]["threshold"] == 0.01 and curve[-1]["threshold"] == 0.99
    mid = [c for c in curve if c["threshold"] == 0.5][0]
    # Perfect model at 0.5: TP=2, FP=0, n=4 -> net benefit 0.5
    assert close(mid["net_benefit"], 0.5)
    assert all(c["treat_none"] == 0.0 for c in curve)


def test_aggregate_patients_averages_rows():
    cohort = Cohort(["a", "a", "b"], np.array([1, 1, 0]),
                    np.array([0.8, 0.6, 0.2]))
    ids, y, s = aggregate_patients(cohort)
    assert ids == ["a", "b"] and list(y) == [1, 0]
    assert close(s[0], 0.7)


def test_aggregate_rejects_inconsistent_labels():
    cohort = Cohort(["a", "a"], np.array([1, 0]), np.array([0.8, 0.6]))
    try:
        aggregate_patients(cohort)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_leakage_check():
    clean = Cohort(["a", "b"], np.array([1, 0]), np.array([0.8, 0.2]),
                   split=["train", "test"])
    assert leakage_check(clean)["n_overlap"] == 0
    leaky = Cohort(["a", "a", "b"], np.array([1, 1, 0]),
                   np.array([0.8, 0.7, 0.2]),
                   split=["train", "test", "test"])
    result = leakage_check(leaky)
    assert result["checkable"] and result["n_overlap"] == 1
    no_split = Cohort(["a"], np.array([1]), np.array([0.8]))
    assert leakage_check(no_split)["checkable"] is False


def test_load_csv_and_analyse(tmp_path=None):
    text = ("patient_id,y_true,y_score,split\n"
            "p1,1,0.9,test\np2,0,0.1,test\np3,1,0.8,train\np4,0,0.2,train\n")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "in.csv"
        path.write_text(text)
        cohort = load_csv(path)
        report = analyse(cohort, prevalence=0.05, n_boot=200)
    # Headline metrics use test patients only.
    assert report.n_patients == 2
    assert report.auc == 1.0
    assert report.ppv_adj is not None
    html = render_html(report)
    assert "<svg" in html and "clinical validity" in html


def test_load_csv_rejects_bad_score():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "in.csv"
        path.write_text("patient_id,y_true,y_score\np1,1,1.5\n")
        try:
            load_csv(path)
        except ValueError:
            return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
