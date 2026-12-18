# honest-validation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zohrehganji/honest-validation/blob/main/examples/demo.ipynb)

Try it in your browser: the Colab demo installs the tool, runs it on the synthetic example CSV, and shows the report. No real patient data.

A small validation toolkit for medical imaging prediction models built on
small cohorts. It answers one question: **how much should you trust this
number?**

Most papers report an AUC and stop. With few cases, that AUC can look
impressive while resting on very little. This tool reports the AUC with a
patient-level confidence interval, checks whether the predicted
probabilities mean what they say (calibration), shows what predictive
values look like at a realistic prevalence rather than the study sample's,
and asks whether using the model would help decisions at all (decision
curve). It also checks whether any patient appears in both your training
and test data.

It will not make a small cohort bigger, fix uncertain labels, or tell you
a model is clinically valid. It makes the uncertainty visible instead of
hiding it behind a single number.

## Install

Install directly from GitHub:

```bash
pip install git+https://github.com/zohrehganji/honest-validation.git
```

Or clone the repository and install from the local copy:

```bash
git clone https://github.com/zohrehganji/honest-validation.git
cd honest-validation
pip install .
```

Requires Python 3.9+ and numpy. Nothing else.

## Usage

Prepare a CSV with one row per prediction:

```csv
patient_id,y_true,y_score,split
SYN-001,1,0.83,test
SYN-002,0,0.21,test
```

- `patient_id` — required. If a patient contributes several rows (two
  eyes, repeated scans, slices), their scores are averaged first and all
  resampling is by patient, not by row.
- `y_true` — required, 0 or 1.
- `y_score` — required, predicted probability between 0 and 1.
- `split` — optional, `train`/`test`. If present, headline metrics use
  test patients only, and patient overlap between splits is reported as
  leakage.
- `subgroup` — optional, carried through for future subgroup reports.

Then:

```bash
honest-validation predictions.csv --prevalence 0.05 --threshold 0.5 --out report.html
```

This prints a short summary and writes a standalone HTML report (inline
CSS and SVG plots, no JavaScript, no external files) that you can open in
a browser, email to a collaborator, or attach to a manuscript supplement.

`--prevalence` is the prevalence in the population where the model would
actually be used. Predictive values from a balanced study sample do not
transfer to screening; this shows what they become.

## What predictions should I give it?

Give it predictions the model made on patients it had never seen:

- **Out-of-fold predictions** from cross-validation: every patient is
  predicted by a model that was not trained on them. This uses all your
  patients in the report without leakage, and it is usually the right
  input for a small cohort.
- Or predictions on a **held-out test set** that played no part in
  training or model selection.

Epoch and hyperparameter selection must happen before the predictions
reach this tool, inside the inner loop of nested cross-validation (or on
a separate validation set). This tool evaluates fixed predictions; it
does not train models and it does not choose epochs or hyperparameters.
If you picked the epoch or hyperparameters by looking at the same
predictions you then report, the numbers will be optimistic, and the tool
cannot detect that from the CSV alone. That part is on you, and it is
exactly the kind of selection bias that makes small-cohort results look
better than they are.

## What the report contains

Five checks, in plain language:

1. **How trustworthy is the AUC?** The AUC comes with a patient-level
   bootstrap 95% confidence interval. With few cases the interval is
   wide, and the report says so instead of letting one number pretend to
   be precise.
2. **Do the probabilities mean what they say?** Calibration bins,
   intercept and slope, and a calibration plot. When the model says
   "70% probability", roughly 70% of those patients should actually have
   the condition.
3. **What happens at a realistic prevalence?** Sensitivity, specificity,
   PPV and NPV at your threshold, plus prevalence-adjusted PPV/NPV.
   Predictive values from a balanced study sample collapse in screening;
   this shows by how much.
4. **Would using it help decisions?** A decision curve: net benefit
   across thresholds versus treat-all and treat-none.
5. **Is there patient leakage?** Whether any patient appears in both
   train and test, or an explicit statement that it could not be checked
   because no split was provided.

Plus the Brier score, and plain warnings when the cohort is small, events
are few, the interval is wide, or calibration bins are too sparse to read.

## What it does not do

- It does not train models, choose epochs or hyperparameters, tune
  thresholds, or select features. It evaluates the fixed predictions you
  give it.
- It does not correct for label uncertainty or spectrum bias. If the
  clinical label is itself a best current estimate, every number here is
  agreement with that estimate, not with ground truth.
- A good report is not evidence of clinical validity. External validation
  on new patients, ideally from another centre, is still required.

## Example

`examples/synthetic-predictions.csv` contains fully synthetic data
(60 invented patients, no real cases) and
`examples/example-report.html` is the report generated from it:

```bash
honest-validation examples/synthetic-predictions.csv \
    --prevalence 0.05 --threshold 0.5 --out examples/example-report.html
```

## Python API

```python
from honest_validation import load_csv, analyse, render_html

cohort = load_csv("predictions.csv")
report = analyse(cohort, threshold=0.5, prevalence=0.05)
print(report.auc, report.auc_ci)
open("report.html", "w").write(render_html(report))
```

## Tests

```bash
python tests/test_core.py        # no pytest needed
python -m pytest                 # if pytest is installed
```

## License

MIT. See [LICENSE](LICENSE).
