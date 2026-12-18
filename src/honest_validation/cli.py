"""Command line interface.

    honest-validation input.csv --prevalence 0.05 --threshold 0.5 \
        --out report.html
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import analyse, load_csv
from .report import render_html


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="honest-validation",
        description="Validate a small-cohort medical imaging prediction "
                    "model honestly: patient-level AUC interval, "
                    "calibration, prevalence-adjusted predictive values, "
                    "decision curve, and a leakage check.")
    parser.add_argument("input", help="CSV with patient_id, y_true, y_score "
                                      "(optional: split, subgroup)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="decision threshold (default 0.5)")
    parser.add_argument("--prevalence", type=float, default=None,
                        help="population prevalence for adjusted PPV/NPV, "
                             "e.g. 0.05")
    parser.add_argument("--out", default="report.html",
                        help="output HTML report (default report.html)")
    parser.add_argument("--title", default="Validation report")
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="bootstrap resamples for the AUC interval")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not 0.0 < args.threshold < 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.prevalence is not None and not 0.0 < args.prevalence < 1.0:
        parser.error("--prevalence must be between 0 and 1")

    try:
        cohort = load_csv(args.input)
        report = analyse(cohort, threshold=args.threshold,
                         prevalence=args.prevalence,
                         n_boot=args.bootstrap, seed=args.seed)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    Path(args.out).write_text(render_html(report, title=args.title),
                              encoding="utf-8")

    tm = report.threshold
    lo, hi = report.auc_ci
    print(f"Patients: {report.n_patients} "
          f"({report.n_events} positive, "
          f"{report.n_patients - report.n_events} negative)")
    print(f"AUC: {report.auc:.3f}  (95% CI {lo:.3f}-{hi:.3f}, "
          "patient-level bootstrap)")
    print(f"Brier score: {report.brier:.3f}")
    print(f"At threshold {tm['threshold']:.2f}: "
          f"sensitivity {tm['sensitivity']:.3f}, "
          f"specificity {tm['specificity']:.3f}, "
          f"PPV {tm['ppv']:.3f}, NPV {tm['npv']:.3f}")
    if report.prevalence_used is not None:
        print(f"At prevalence {report.prevalence_used:.1%}: "
              f"PPV {report.ppv_adj:.3f}, NPV {report.npv_adj:.3f}")
    print(f"Calibration intercept {report.calib_intercept:.3f}, "
          f"slope {report.calib_slope:.3f} (ideal 0 and 1)")
    print(f"Leakage: {report.leakage['message']}")
    for warning in report.warnings:
        print(f"warning: {warning}")
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
