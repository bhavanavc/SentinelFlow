# SentinelFlow — Lightweight & Explainable Network Intrusion Detection

A Python research prototype combining machine learning, information security,
and computer systems. It classifies tabular network flows and flags deviations
from benign traffic. It is a defensive offline research tool, not a production
IDS and not an attack generator.

## 1. Setup (Windows / VS Code)

Install Python 3.10–3.12, extract this ZIP, open the sentinel_flow folder in VS
Code, and open its terminal. Run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe cli.py train --data data/demo.csv --holdout unseen_pattern
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS/Linux use `.venv/bin/python` in place of the Windows interpreter.
The local dashboard URL is printed in the terminal. The bundled synthetic CSV
is ready to use; no real traffic capture, administrator permission, API key, GPU
or external account is necessary. If desired, regenerate with:

```bash
python cli.py demo --rows 1800
```

After activating your environment (or replacing python with its full path),
run the following commands.

## 2. What the code does

1. Normalize headers; reject invalid input; remove exact duplicate rows in CLI.
2. Reserve an attack category for testing only, if specified. Split remaining
   records into 60% training, 20% calibration, and 20% test.
3. Select numeric columns and fit median imputers using training data only.
4. Train a supervised Random Forest using known labels; train Isolation Forest
   exclusively on benign training flows.
5. Calibrate thresholds jointly on the calibration split to maximize recall
   subject to an empirical false-positive budget (5% by default).
6. Flag a flow if either branch triggers. Compare each branch against the hybrid
   and evaluate held-out category recall on untouched test rows.
7. Explain individual scores by replacing each feature separately with its
   training median and measuring signed score change. This is interpretable
   local sensitivity, not SHAP, not a calibrated probability for Isolation
   Forest, and not proof of causality.
8. Measure batch inference latency, throughput, process CPU-time utilization, and
   sampled process memory. Save a model, report and test predictions.

The RF score is its predicted class probability (not necessarily calibrated);
the Isolation Forest score is negative score_samples, larger = more anomalous.
An alert is an item for review, not confirmation of a security incident.

## 3. Use a trained detector

```bash
python cli.py score --data data/demo.csv --output predictions.csv
python cli.py explain --data data/demo.csv --row 0
python cli.py benchmark --data data/demo.csv --batch-size 128
python cli.py replay --data data/demo.csv --batch-size 50 --interval 0.5
python -m unittest discover -s tests -v
```

Replay processes existing CSV records in sequential batches with a delay. It
simulates streaming inference; it neither captures live traffic nor generates
attacks. Never load a joblib model from an untrusted source.

## 4. Real data and research experiment

Obtain an authorized network-flow CSV from a dataset such as CICIDS2017 or
UNSW-NB15. Review its license, labels, schema, collection design and limitations.
Data is not bundled. The model accepts numeric flow-level features; IP addresses,
common IDs, labels and common port fields are excluded by default. Other dataset-
specific identifiers and leakage columns must be manually excluded. Non-numeric
features are not used by this baseline.

Example, assuming a multiclass Label column and a real category matching the
holdout exactly (case-insensitive; replace the example with your actual label):

```bash
python cli.py train --data data/real_flows.csv --label Label --benign BENIGN --holdout "your_attack_category"
python experiment.py --data data/real_flows.csv --label Label --benign BENIGN --holdout "your_attack_category" --reduced 10
```

For UNSW-NB15, verify whether the attack category field is `attack_cat` and
whether benign is labeled `Normal` before using it. Use the multiclass category,
not only binary labels, for a held-out category experiment. `--exclude` accepts
additional column names. Use a CSV that has one row per flow and consistent
units. For temporal splits, sort the source by actual collection time BEFORE
running with `--split chronological`; this option preserves input order for
known classes and does not parse timestamps. With a holdout, all examples of the
held-out class are added to test regardless of time. For a strictly temporal
experiment, omit `--holdout` and define time boundaries externally.

Training and reduced-feature experiment use the same seeded split. The
experiment writes full/reduced JSON and comparison.csv. System performance in
the comparison applies to the combined model only, not to isolated branches.
Compare several seeds/collection days and independent datasets for publishable
claims; random flow splits may contain correlated flows. Exact duplicate removal
alone does not prevent session/host or near-duplicate leakage. Grouping by
capture or session and external validation are recommended before publication.
For large CSVs, start with a representative subset; this implementation loads
the file into RAM and fits both models in memory.

## 5. Files

- `cli.py`: train, score, replay, explain, benchmark, and generate demo data.
- `app.py`: Streamlit dashboard for evaluation, uploading CSV flows, explanations,
  and benchmarking.
- `experiment.py`: compare full vs reduced feature sets.
- `sentinel/data.py`: normalization, labels, splitting, features.
- `sentinel/model.py`: training, calibration, scoring, evaluation, explanations.
- `sentinel/demo.py`: synthetic sample generator.
- `data/demo.csv`: generated sample (1,800 rows).
- `examples/demo_report.json`: actual output of the sample training run.
- `tests/test_pipeline.py`: automated tests.
- `requirements.txt`: dependencies.

Training produces `artifacts/detector.joblib`, `artifacts/report.json` and
`artifacts/test_predictions.csv`. The model is not bundled; generate it locally
to match the installed scikit-learn version.

## 6. Initial validation

12 unit tests passed on Python 3.12.16, scikit-learn 1.8.0, pandas 2.2.3.
The demo training, scoring, explanation, offline replay and feature-reduction
experiment were run. Dashboard source compiled, but Streamlit was not installed
in the test environment, so browser rendering was not verified.

The demo records are deliberately synthetic and fairly separable; high demo
metrics have no bearing on real intrusion detection. The test sample contains
464 flows, including 130 examples from an unseen synthetic category. The
reported 5% FPR constraint applies to calibration only, not a guarantee on test
or future data. Sampled peak RSS includes process state and can miss transient
allocations. Benchmark timing depends on hardware, batch size and load.

## 7. Suggested research question

Can a hybrid detector using fewer network flow features improve detection of
unseen categories while keeping the false alarm rate and inference cost low?
This is a hypothesis, not a claim of research novelty. Conduct a literature
review and compare against independently tuned baselines before making claims.
