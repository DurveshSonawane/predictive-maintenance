# Predictive Maintenance | Applied Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

**Portfolio highlights:** 10,000 observations, imbalanced failure classification, reproducible preprocessing, baseline comparison, tests and a model card. On 2,000 held-out observations, logistic regression reached **82.35% failure recall** and **14.18% failure precision**. It detected 56 of 68 failures and flagged 339 normal observations, so most alerts would require review.

[Model card](MODEL_CARD.md) · [Test report](TEST_REPORT.md) · [Evaluation reports](reports/)


## Objective

This project profiles the AI4I 2020 predictive-maintenance benchmark and compares a transparent deterministic screening rule with a majority-class dummy and a balanced logistic-regression baseline. It is an offline, educational evaluation and is not a production failure-prediction system.
![Local predictive maintenance dashboard with sensor inputs and model status](assets/dashboard.jpg)

## Run the dashboard locally

Install Python 3.13 and Node.js. Run the backend from the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the repository root:

```sh
cd frontend
npm ci
npm run dev
```

Open [the dashboard](http://localhost:3000). The [API health endpoint](http://127.0.0.1:8000/health) reports whether the bundled model loaded. The saved model's dependency versions are listed in its [metadata](data/processed/models/logistic_regression_metadata.json).

## Dataset

The project uses the public AI4I 2020 Predictive Maintenance dataset, supplied at `data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv`. The file contains 10,000 rows and 14 columns. The target is `Machine failure`: 9,661 normal observations (class 0) and 339 failures (class 1), a 3.39% positive rate. The raw CSV must remain unchanged; all profiling, validation, training, and evaluation read it without modifying it.

The model uses `Type` and five sensor measurements: air temperature, process temperature, rotational speed, torque, and tool wear. Identifiers and failure-mode labels are excluded from model inputs.

## Repository layout

| Path | Purpose |
|---|---|
| `data/raw/` | Supplied source dataset; keep unchanged. |
| `data/notebooks/main.ipynb` | Project notebook containing the existing analysis. |
| `data/processed/` | Generated deterministic screening output and trained model artifacts. |
| `src/profiling/` | Dataset profiling and validation scripts. |
| `src/rules/deterministic_baseline.py` | Prototype torque/wear screening rules and review flags. |
| `src/preprocessing.py` | Feature/target validation and scikit-learn preprocessing pipeline. |
| `src/models/train_model.py` | Trains and saves the logistic-regression pipeline and metadata. |
| `src/evaluation/` | Deterministic and ML evaluation scripts, plus notebook execution. |
| `tests/` | Unit and workflow tests. |
| `reports/` | Data-quality, deterministic, preprocessing, and ML reports. |
| `MODEL_CARD.md` | Intended use, modeling details, and limitations. |
| `requirements.txt` | Python package requirements. |

## Environment setup

Use Python 3.13 (the recorded training runtime) and run these commands from the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running the project

The preprocessing module has no standalone command-line entry point. Its feature selection, one-hot encoding, and scaling pipeline is run and fitted on training rows as part of model training. The data profiling and validation utilities can be run independently:

```powershell
python -m src.profiling.profile_data --csv data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv
python -m src.profiling.validate_data --csv data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv
```

Generate deterministic screening results before evaluating them, then train/evaluate the ML baselines, run tests, or execute the notebook:

```powershell
python -m src.rules.deterministic_baseline --csv data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv
python -m src.evaluation.evaluate_baseline
python -m src.models.train_model
python -m src.evaluation.evaluate_model
python -m pytest tests/ -v --basetemp=.test-tmp -p no:cacheprovider
python -m src.evaluation.execute_notebook
```

Notebook execution refreshes and saves outputs in `data/notebooks/main.ipynb`.

## Held-out results

The following rows are from the common 2,000-row held-out comparison in `reports/ml_evaluation.md`. Precision, recall, and F1 are for the failure class (1); confusion counts are TN, FP, FN, TP.

| Method | Accuracy | Failure precision | Failure recall | Failure F1 | Macro-F1 | Balanced accuracy | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier (most frequent) | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.4914 | 0.5000 | 1932 / 0 / 68 / 0 |
| Logistic Regression | 0.8245 | 0.1418 | 0.8235 | 0.2419 | 0.5713 | 0.8240 | 1593 / 339 / 12 / 56 |
| Deterministic screening baseline | 0.7970 | 0.1244 | 0.8235 | 0.2162 | 0.5498 | 0.8098 | 1538 / 394 / 12 / 56 |

The deterministic result in this table applies the rules to the same held-out rows. `reports/deterministic_evaluation.md` separately reports a historical evaluation over all 10,000 observations; that all-data result is not directly comparable to the held-out metrics.

## Reproducibility and artifacts

ML evaluation uses a stratified 80/20 `train_test_split` with random seed 42. The categorical encoder and numeric scaler are members of the model pipeline and are fitted on training data only. No threshold tuning is done on the held-out set. Training writes:

- `data/processed/models/logistic_regression.joblib`
- `data/processed/models/logistic_regression_metadata.json`

Metadata records the split details, selected features, package versions, and training timestamp. The evaluation command writes `reports/ml_evaluation.json` and `reports/ml_evaluation.md`.

## Limitations and review

- This is a public benchmark evaluation; it does not establish performance or reliability in production.
- The dataset has no event timestamp, so temporal or future-time validation is not performed.
- The deterministic screening thresholds (torque at 50 Nm and tool wear at 200 minutes) are provisional assumptions, not certified operating limits.
- Logistic-regression scores are not calibrated failure probabilities. Its class weighting changes the precision/recall trade-off and produces false positives.
- Every flag and score requires qualified human review alongside machine context. Do not use the output for autonomous maintenance, safety, warranty, or certified failure decisions.

## AI-use disclosure

AI assistance was used to review the repository, regenerate the model and its runtime-version metadata, and draft this README. The existing project materials do not document additional AI-generated code or content, so this disclosure makes no claim about their authorship.
