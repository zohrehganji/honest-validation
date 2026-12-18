"""Core statistics for honest-validation.

Everything here is deliberately small and explicit. No scikit-learn,
no pandas: just numpy and the standard library, so the calculations
can be read and checked line by line.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- data

@dataclass
class Cohort:
    patient_id: list
    y_true: np.ndarray
    y_score: np.ndarray
    split: list | None = None
    subgroup: list | None = None

    @property
    def n_rows(self) -> int:
        return len(self.patient_id)

    @property
    def n_patients(self) -> int:
        return len(set(self.patient_id))


def load_csv(path) -> Cohort:
    """Load a predictions CSV.

    Required columns: patient_id, y_true (0/1), y_score (0-1).
    Optional columns: split (e.g. train/test), subgroup.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        for required in ("patient_id", "y_true", "y_score"):
            if required not in cols:
                raise ValueError(f"CSV is missing required column: {required}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV has no data rows")

    patient_id, y_true, y_score = [], [], []
    split = [] if "split" in cols else None
    subgroup = [] if "subgroup" in cols else None
    for i, row in enumerate(rows, start=2):
        pid = str(row[cols["patient_id"]]).strip()
        if not pid:
            raise ValueError(f"row {i}: empty patient_id")
        try:
            yt = float(row[cols["y_true"]])
            ys = float(row[cols["y_score"]])
        except (TypeError, ValueError):
            raise ValueError(f"row {i}: y_true and y_score must be numbers") from None
        if yt not in (0.0, 1.0):
            raise ValueError(f"row {i}: y_true must be 0 or 1, got {yt}")
        if not 0.0 <= ys <= 1.0:
            raise ValueError(f"row {i}: y_score must be between 0 and 1, got {ys}")
        patient_id.append(pid)
        y_true.append(int(yt))
        y_score.append(ys)
        if split is not None:
            split.append(str(row[cols["split"]]).strip().lower())
        if subgroup is not None:
            subgroup.append(str(row[cols["subgroup"]]).strip())
    return Cohort(patient_id, np.array(y_true), np.array(y_score, dtype=float),
                  split, subgroup)


def aggregate_patients(cohort: Cohort):
    """Collapse rows to one record per patient.

    Multiple rows per patient (two eyes, repeated scans, slices) are
    averaged by score. The label must be consistent within a patient;
    if it is not, that is a data problem and we say so.
    Returns (patient_ids, y_true, y_score).
    """
    by_patient: dict[str, list] = {}
    for pid, yt, ys in zip(cohort.patient_id, cohort.y_true, cohort.y_score):
        by_patient.setdefault(pid, []).append((int(yt), float(ys)))
    ids, y, s = [], [], []
    for pid in sorted(by_patient):
        entries = by_patient[pid]
        labels = {e[0] for e in entries}
        if len(labels) > 1:
            raise ValueError(f"patient {pid!r} has inconsistent y_true values")
        ids.append(pid)
        y.append(entries[0][0])
        s.append(float(np.mean([e[1] for e in entries])))
    return ids, np.array(y), np.array(s, dtype=float)


# ---------------------------------------------------------------- metrics

def auc(y_true, y_score) -> float:
    """Rank-based AUC (Mann-Whitney), ties get average ranks."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0  # 1-based average rank
        i = j + 1
    rank_sum_pos = ranks[y == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auc_ci(y_true, y_score, n_boot=2000, seed=42, alpha=0.05):
    """Percentile bootstrap CI, resampling patients (rows here are
    already one per patient). Returns (lo, hi, n_valid)."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue  # single-class resample: AUC undefined
        estimates.append(auc(yb, s[idx]))
    if len(estimates) < 100:
        return float("nan"), float("nan"), len(estimates)
    lo = float(np.quantile(estimates, alpha / 2))
    hi = float(np.quantile(estimates, 1 - alpha / 2))
    return lo, hi, len(estimates)


def brier(y_true, y_score) -> float:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    return float(np.mean((s - y) ** 2))


def threshold_metrics(y_true, y_score, threshold=0.5) -> dict:
    y = np.asarray(y_true)
    pred = np.asarray(y_score, dtype=float) >= threshold
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    def ratio(a, b):
        return a / b if b else float("nan")

    return {
        "threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "accuracy": ratio(tp + tn, tp + fp + tn + fn),
        "balanced_accuracy": (ratio(tp, tp + fn) + ratio(tn, tn + fp)) / 2,
    }


def prevalence_adjusted(sensitivity, specificity, prevalence):
    """PPV/NPV at a prevalence different from the study sample."""
    p = prevalence
    ppv = (sensitivity * p) / (sensitivity * p + (1 - specificity) * (1 - p))
    npv = (specificity * (1 - p)) / (specificity * (1 - p) + (1 - sensitivity) * p)
    return float(ppv), float(npv)


# ---------------------------------------------------------------- calibration

def calibration_bins(y_true, y_score, n_bins=10):
    """Equal-width bins over [0, 1]. Empty bins are reported as empty,
    not silently dropped."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    bins = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (s >= lo) & (s < hi) if b < n_bins - 1 else (s >= lo) & (s <= hi)
        n = int(mask.sum())
        bins.append({
            "lo": float(lo), "hi": float(hi), "n": n,
            "mean_score": float(s[mask].mean()) if n else float("nan"),
            "observed_rate": float(y[mask].mean()) if n else float("nan"),
            "events": int(y[mask].sum()) if n else 0,
        })
    return bins


def calibration_intercept_slope(y_true, y_score, eps=1e-6):
    """Logistic regression of y on logit(score), Newton-Raphson.

    Intercept 0 and slope 1 mean perfect calibration-in-the-large and
    spread. Returns (intercept, slope) or (nan, nan) if it does not
    converge (common with tiny or perfectly separated data).
    """
    y = np.asarray(y_true, dtype=float)
    s = np.clip(np.asarray(y_score, dtype=float), eps, 1 - eps)
    x = np.log(s / (1 - s))
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(100):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        W = p * (1 - p)
        grad = X.T @ (y - p)
        hess = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            return float(beta[0]), float(beta[1])
        if np.max(np.abs(beta)) > 50:  # separation: diverging
            return float("nan"), float("nan")
    return float("nan"), float("nan")


# ---------------------------------------------------------------- decision curve

def decision_curve(y_true, y_score, thresholds=None):
    """Net benefit of the model vs treat-all and treat-none."""
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    n = len(y)
    prevalence = y.mean()
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    rows = []
    for t in thresholds:
        pred = s >= t
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        odds = t / (1 - t)
        rows.append({
            "threshold": float(t),
            "net_benefit": tp / n - (fp / n) * odds,
            "treat_all": prevalence - (1 - prevalence) * odds,
            "treat_none": 0.0,
        })
    return rows


# ---------------------------------------------------------------- leakage

def leakage_check(cohort: Cohort) -> dict:
    """Patient overlap between train and test splits, if labelled."""
    if cohort.split is None:
        return {"checkable": False,
                "message": "No split column in the CSV, so patient overlap "
                           "between training and test data cannot be checked. "
                           "This does not mean there is no leakage."}
    train = {pid for pid, sp in zip(cohort.patient_id, cohort.split) if sp == "train"}
    test = {pid for pid, sp in zip(cohort.patient_id, cohort.split) if sp == "test"}
    if not train or not test:
        return {"checkable": False,
                "message": "Split column present but train/test labels were not "
                           "both found, so overlap cannot be checked."}
    overlap = sorted(train & test)
    return {
        "checkable": True,
        "n_train_patients": len(train),
        "n_test_patients": len(test),
        "n_overlap": len(overlap),
        "overlap_ids": overlap[:20],
        "message": (f"{len(overlap)} patient(s) appear in both train and test. "
                    "Performance on those patients is not an honest estimate."
                    if overlap else
                    "No patient appears in both train and test splits."),
    }


# ---------------------------------------------------------------- warnings

def honest_warnings(n_patients, n_events, ci_lo, ci_hi, bins) -> list:
    warnings = []
    if n_patients < 100:
        warnings.append(
            f"Small cohort: {n_patients} patients. Every number in this "
            "report is an estimate with wide uncertainty, not a settled fact.")
    if n_events < 20:
        warnings.append(
            f"Only {n_events} positive cases. Sensitivity, calibration and "
            "the AUC interval are all fragile at this count.")
    if not math.isnan(ci_lo) and (ci_hi - ci_lo) > 0.20:
        warnings.append(
            f"The AUC confidence interval is wide ({ci_lo:.2f} to {ci_hi:.2f}). "
            "The true discrimination could plausibly sit anywhere in that range.")
    nonempty = [b for b in bins if b["n"] > 0]
    sparse = [b for b in nonempty if b["n"] < 10]
    if sparse:
        warnings.append(
            f"{len(sparse)} of {len(nonempty)} calibration bins contain fewer "
            "than 10 patients, so the calibration curve is unstable. "
            "Read it as a rough shape, not a measurement.")
    warnings.append(
        "These numbers assume the predictions are out-of-fold (each patient "
        "predicted by a model that never saw them in training) or from a "
        "held-out test set. If epochs or hyperparameters were selected by "
        "looking at these same predictions, the numbers are optimistic, and "
        "this tool cannot detect that from the CSV alone.")
    warnings.append(
        "This report describes performance in this sample only. It does not "
        "establish clinical validity, safety, or usefulness in any other "
        "population. External validation on new patients is still required.")
    return warnings


@dataclass
class Report:
    n_rows: int
    n_patients: int
    n_events: int
    prevalence_sample: float
    auc: float
    auc_ci: tuple
    brier: float
    threshold: dict
    prevalence_used: float | None
    ppv_adj: float | None
    npv_adj: float | None
    bins: list
    calib_intercept: float
    calib_slope: float
    curve: list
    leakage: dict
    warnings: list = field(default_factory=list)


def analyse(cohort: Cohort, threshold=0.5, prevalence=None,
            n_boot=2000, seed=42) -> Report:
    """Patient-level analysis. If a split column marks test rows, the
    headline metrics use test patients only."""
    ids, y, s = aggregate_patients(cohort)
    # Restrict to test patients when a usable split exists.
    if cohort.split is not None:
        test_ids = {pid for pid, sp in zip(cohort.patient_id, cohort.split)
                    if sp == "test"}
        if test_ids and len(test_ids) < len(ids):
            keep = [i for i, pid in enumerate(ids) if pid in test_ids]
            ids = [ids[i] for i in keep]
            y, s = y[keep], s[keep]
    a = auc(y, s)
    lo, hi, _ = bootstrap_auc_ci(y, s, n_boot=n_boot, seed=seed)
    tm = threshold_metrics(y, s, threshold)
    ppv_adj = npv_adj = None
    if prevalence is not None:
        ppv_adj, npv_adj = prevalence_adjusted(
            tm["sensitivity"], tm["specificity"], prevalence)
    bins = calibration_bins(y, s)
    intercept, slope = calibration_intercept_slope(y, s)
    return Report(
        n_rows=cohort.n_rows,
        n_patients=len(ids),
        n_events=int(y.sum()),
        prevalence_sample=float(y.mean()),
        auc=a, auc_ci=(lo, hi), brier=brier(y, s), threshold=tm,
        prevalence_used=prevalence, ppv_adj=ppv_adj, npv_adj=npv_adj,
        bins=bins, calib_intercept=intercept, calib_slope=slope,
        curve=decision_curve(y, s),
        leakage=leakage_check(cohort),
        warnings=honest_warnings(len(ids), int(y.sum()), lo, hi, bins),
    )
