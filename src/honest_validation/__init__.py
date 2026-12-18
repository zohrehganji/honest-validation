"""honest-validation: patient-level validation for small-cohort
medical imaging prediction models."""
from .core import (Cohort, Report, aggregate_patients, analyse, auc,
                   bootstrap_auc_ci, brier, calibration_bins,
                   calibration_intercept_slope, decision_curve,
                   leakage_check, load_csv, prevalence_adjusted,
                   threshold_metrics)
from .report import render_html

__version__ = "0.1.0"

__all__ = [
    "Cohort", "Report", "aggregate_patients", "analyse", "auc",
    "bootstrap_auc_ci", "brier", "calibration_bins",
    "calibration_intercept_slope", "decision_curve", "leakage_check",
    "load_csv", "prevalence_adjusted", "render_html", "threshold_metrics",
    "__version__",
]
