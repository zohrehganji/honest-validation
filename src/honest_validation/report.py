"""Standalone HTML report: inline CSS, inline SVG, no JavaScript,
no external assets. Open it in any browser, email it, archive it."""
from __future__ import annotations

import html
import math

from .core import Report


def _fmt(x, digits=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    return f"{x:.{digits}f}"


def _svg_calibration(bins, width=460, height=340):
    pad_l, pad_b, pad_t, pad_r = 46, 38, 14, 14
    w, h = width - pad_l - pad_r, height - pad_b - pad_t

    def px(v):
        return pad_l + v * w

    def py(v):
        return pad_t + (1 - v) * h

    parts = [f'<svg width="{width}" height="{height}" role="img" '
             f'aria-label="Calibration plot">']
    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" '
                 'fill="#fbfbfc" stroke="#d8dde3"/>')
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{px(t)}" y1="{py(0)}" x2="{px(t)}" y2="{py(1)}" '
                     'stroke="#e7ebef"/>')
        parts.append(f'<line x1="{px(0)}" y1="{py(t)}" x2="{px(1)}" y2="{py(t)}" '
                     'stroke="#e7ebef"/>')
        parts.append(f'<text x="{px(t)}" y="{height - 20}" font-size="11" '
                     f'text-anchor="middle" fill="#555">{t:.2f}</text>')
        parts.append(f'<text x="{pad_l - 6}" y="{py(t) + 4}" font-size="11" '
                     f'text-anchor="end" fill="#555">{t:.2f}</text>')
    parts.append(f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(1)}" '
                 'stroke="#9aa5b1" stroke-dasharray="5 4"/>')
    pts = [(b["mean_score"], b["observed_rate"], b["n"])
           for b in bins if b["n"] > 0]
    if len(pts) > 1:
        poly = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y, _ in pts)
        parts.append(f'<polyline points="{poly}" fill="none" '
                     'stroke="#1f5fa8" stroke-width="2"/>')
    for x, y, n in pts:
        r = 3 + min(6, math.sqrt(n))
        parts.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="{r:.1f}" '
                     'fill="#1f5fa8" fill-opacity="0.75"/>')
    parts.append(f'<text x="{pad_l + w / 2}" y="{height - 4}" font-size="12" '
                 'text-anchor="middle" fill="#333">Mean predicted probability</text>')
    parts.append(f'<text x="14" y="{pad_t + h / 2}" font-size="12" '
                 f'transform="rotate(-90 14 {pad_t + h / 2})" '
                 'text-anchor="middle" fill="#333">Observed event rate</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_decision_curve(curve, width=460, height=340):
    pad_l, pad_b, pad_t, pad_r = 52, 38, 14, 14
    w, h = width - pad_l - pad_r, height - pad_b - pad_t
    xs = [r["threshold"] for r in curve]
    ys = [r["net_benefit"] for r in curve] + [r["treat_all"] for r in curve] + [0.0]
    y_max = max(ys) * 1.1 if max(ys) > 0 else 0.1
    y_min = min(min(ys), -0.02)
    # Clip the treat-all plunge so the useful range stays readable.
    y_min = max(y_min, -0.5 * y_max)

    def px(v):
        return pad_l + v * w

    def py(v):
        v = max(min(v, y_max), y_min)
        return pad_t + (y_max - v) / (y_max - y_min) * h

    def line(key, colour, dash=""):
        pts = " ".join(f"{px(r['threshold']):.1f},{py(r[key]):.1f}" for r in curve)
        return (f'<polyline points="{pts}" fill="none" stroke="{colour}" '
                f'stroke-width="2" {dash}/>')

    parts = [f'<svg width="{width}" height="{height}" role="img" '
             'aria-label="Decision curve">']
    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" '
                 'fill="#fbfbfc" stroke="#d8dde3"/>')
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<text x="{px(t)}" y="{height - 20}" font-size="11" '
                     f'text-anchor="middle" fill="#555">{t:.2f}</text>')
    for frac in (0, 0.5, 1.0):
        v = y_min + frac * (y_max - y_min)
        parts.append(f'<text x="{pad_l - 6}" y="{py(v) + 4}" font-size="11" '
                     f'text-anchor="end" fill="#555">{v:.2f}</text>')
    parts.append(line("treat_all", "#b0653a", 'stroke-dasharray="5 4"'))
    parts.append(line("treat_none", "#9aa5b1"))
    parts.append(line("net_benefit", "#1f5fa8"))
    lx = pad_l + 10
    for i, (label, colour) in enumerate(
            [("Model", "#1f5fa8"), ("Treat all", "#b0653a"),
             ("Treat none", "#9aa5b1")]):
        y = pad_t + 16 + i * 17
        parts.append(f'<line x1="{lx}" y1="{y - 4}" x2="{lx + 22}" y2="{y - 4}" '
                     f'stroke="{colour}" stroke-width="2"/>')
        parts.append(f'<text x="{lx + 28}" y="{y}" font-size="12" '
                     f'fill="#333">{label}</text>')
    parts.append(f'<text x="{pad_l + w / 2}" y="{height - 4}" font-size="12" '
                 'text-anchor="middle" fill="#333">Threshold probability</text>')
    parts.append(f'<text x="14" y="{pad_t + h / 2}" font-size="12" '
                 f'transform="rotate(-90 14 {pad_t + h / 2})" '
                 'text-anchor="middle" fill="#333">Net benefit</text>')
    parts.append("</svg>")
    return "".join(parts)


CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
  color: #1c2733; margin: 0; background: #f4f6f8; }
main { max-width: 880px; margin: 0 auto; padding: 32px 24px 56px;
  background: #fff; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 18px; margin: 34px 0 10px; border-bottom: 2px solid #1f5fa8;
  padding-bottom: 5px; }
p, li { line-height: 1.55; font-size: 15px; }
.sub { color: #5a6a78; margin-top: 0; }
table { border-collapse: collapse; margin: 12px 0; font-size: 14px; }
th, td { border: 1px solid #d8dde3; padding: 6px 12px; text-align: right; }
th { background: #eef3f8; }
td:first-child, th:first-child { text-align: left; }
.warn { background: #fff7e8; border: 1px solid #e3c07a; border-radius: 6px;
  padding: 12px 18px; }
.warn li { margin: 6px 0; }
.plots { display: flex; flex-wrap: wrap; gap: 18px; }
figure { margin: 0; }
figcaption { font-size: 13px; color: #5a6a78; max-width: 460px; }
.headline { display: flex; flex-wrap: wrap; gap: 14px; margin: 18px 0; }
.card { border: 1px solid #d8dde3; border-radius: 8px; padding: 12px 18px;
  min-width: 150px; }
.card .v { font-size: 24px; font-weight: 650; color: #1f5fa8; }
.card .k { font-size: 12.5px; color: #5a6a78; text-transform: uppercase;
  letter-spacing: 0.04em; }
footer { margin-top: 44px; color: #5a6a78; font-size: 13px;
  border-top: 1px solid #d8dde3; padding-top: 12px; }
"""


def render_html(report: Report, title="Validation report") -> str:
    r = report
    tm = r.threshold
    lo, hi = r.auc_ci
    e = html.escape

    warn_items = "".join(f"<li>{e(w)}</li>" for w in r.warnings)

    bin_rows = "".join(
        f"<tr><td>{b['lo']:.1f}–{b['hi']:.1f}</td><td>{b['n']}</td>"
        f"<td>{b['events']}</td><td>{_fmt(b['mean_score'])}</td>"
        f"<td>{_fmt(b['observed_rate'])}</td></tr>"
        for b in r.bins)

    curve_rows = "".join(
        f"<tr><td>{c['threshold']:.2f}</td><td>{_fmt(c['net_benefit'], 4)}</td>"
        f"<td>{_fmt(c['treat_all'], 4)}</td><td>0</td></tr>"
        for c in r.curve if round(c["threshold"] * 100) % 5 == 0)

    prevalence_block = ""
    if r.prevalence_used is not None:
        prevalence_block = f"""
        <p>At a population prevalence of {r.prevalence_used:.1%} (instead of
        the {r.prevalence_sample:.1%} in this sample), the same sensitivity
        and specificity give <strong>PPV {_fmt(r.ppv_adj)}</strong> and
        <strong>NPV {_fmt(r.npv_adj)}</strong>. Predictive values move with
        prevalence; the sample values above do not transfer to a screening
        population on their own.</p>"""

    leak = r.leakage
    leak_block = f"<p>{e(leak['message'])}</p>"
    if leak.get("checkable"):
        leak_block += (f"<p>Train patients: {leak['n_train_patients']}; "
                       f"test patients: {leak['n_test_patients']}; "
                       f"overlap: {leak['n_overlap']}.</p>")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title><style>{CSS}</style></head>
<body><main>
<h1>{e(title)}</h1>
<p class="sub">Patient-level validation · {r.n_patients} patients
({r.n_events} positive, {r.n_patients - r.n_events} negative) ·
sample prevalence {r.prevalence_sample:.1%} · {r.n_rows} input rows</p>

<div class="headline">
  <div class="card"><div class="k">AUC</div>
    <div class="v">{_fmt(r.auc)}</div>
    <div>95% CI {_fmt(lo)}–{_fmt(hi)}</div></div>
  <div class="card"><div class="k">Brier score</div>
    <div class="v">{_fmt(r.brier)}</div>
    <div>lower is better</div></div>
  <div class="card"><div class="k">Sensitivity @ {tm['threshold']:.2f}</div>
    <div class="v">{_fmt(tm['sensitivity'])}</div>
    <div>specificity {_fmt(tm['specificity'])}</div></div>
  <div class="card"><div class="k">PPV @ {tm['threshold']:.2f}</div>
    <div class="v">{_fmt(tm['ppv'])}</div>
    <div>NPV {_fmt(tm['npv'])}</div></div>
</div>

<h2>Read this first</h2>
<div class="warn"><ul>{warn_items}</ul></div>

<h2>Discrimination</h2>
<p>AUC {_fmt(r.auc)} with a patient-level bootstrap 95% confidence interval
of {_fmt(lo)} to {_fmt(hi)}. Resampling was by patient, not by row, so
patients contributing several images do not count several times. The
interval describes sampling uncertainty in this cohort; it does not remove
bias from how the cohort or the labels were assembled.</p>

<h2>Threshold performance</h2>
<table>
<tr><th>Measure</th><th>Value</th></tr>
<tr><td>Threshold</td><td>{tm['threshold']:.2f}</td></tr>
<tr><td>True positives / false negatives</td><td>{tm['tp']} / {tm['fn']}</td></tr>
<tr><td>True negatives / false positives</td><td>{tm['tn']} / {tm['fp']}</td></tr>
<tr><td>Sensitivity</td><td>{_fmt(tm['sensitivity'])}</td></tr>
<tr><td>Specificity</td><td>{_fmt(tm['specificity'])}</td></tr>
<tr><td>PPV (sample prevalence)</td><td>{_fmt(tm['ppv'])}</td></tr>
<tr><td>NPV (sample prevalence)</td><td>{_fmt(tm['npv'])}</td></tr>
<tr><td>Balanced accuracy</td><td>{_fmt(tm['balanced_accuracy'])}</td></tr>
</table>
{prevalence_block}

<h2>Calibration</h2>
<p>Calibration intercept {_fmt(r.calib_intercept)} (0 is ideal) and slope
{_fmt(r.calib_slope)} (1 is ideal), from logistic regression of the outcome
on the logit of the predicted probability. Brier score {_fmt(r.brier)}.
Point size in the plot grows with the number of patients in the bin.</p>
<div class="plots"><figure>{_svg_calibration(r.bins)}
<figcaption>Dashed line: perfect calibration. Bins with few patients are
unstable; treat the shape as indicative only.</figcaption></figure></div>
<table>
<tr><th>Predicted bin</th><th>Patients</th><th>Events</th>
<th>Mean predicted</th><th>Observed rate</th></tr>
{bin_rows}
</table>

<h2>Decision curve</h2>
<p>Net benefit across threshold probabilities, against treating everyone and
treating no one. The model helps only where its curve sits above both
reference strategies, and only for thresholds that reflect a real clinical
trade-off between missing a case and a false alarm.</p>
<div class="plots"><figure>{_svg_decision_curve(r.curve)}
<figcaption>Net benefit in units of true positives per patient, penalised
for false positives at each threshold.</figcaption></figure></div>
<table>
<tr><th>Threshold</th><th>Model</th><th>Treat all</th><th>Treat none</th></tr>
{curve_rows}
</table>

<h2>Leakage check</h2>
{leak_block}

<footer>Generated by honest-validation. This report summarises performance in
one sample. It is not evidence of clinical validity and must not be used to
justify clinical deployment.</footer>
</main></body></html>
"""
