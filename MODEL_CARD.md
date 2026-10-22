# Model Card: AI4I Balanced Logistic Regression

## Model details

- **Name and version:** AI4I balanced logistic regression, metadata version `1.0.0`.
- **Implementation:** scikit-learn `LogisticRegression(class_weight="balanced", random_state=42, max_iter=2000)` within a preprocessing pipeline; default classifier threshold is 0.5.
- **Saved artifacts:** `data/processed/models/logistic_regression.joblib` and `data/processed/models/logistic_regression_metadata.json`.
- **Recorded training runtime:** Python 3.13.15, pandas 3.0.6, scikit-learn 1.9.1, joblib 1.6.0, as recorded by the current artifact metadata. Training records versions dynamically when run.
- **Status:** Experimental offline baseline. No production validation or certification.

## Intended use and prohibited uses

Use this model to reproduce an educational baseline evaluation on the AI4I 2020 dataset or to explore human-reviewed decision support in a controlled prototype. It is not suitable for autonomous maintenance actions, production alarms, equipment shutdown, safety determinations, warranty decisions, or certified failure prediction. A qualified maintenance professional must review every result in context.

## Dataset and target

The training source is the public UCI AI4I 2020 Predictive Maintenance Dataset at `data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv`. The raw dataset must remain unchanged. The observed CSV has 10,000 rows: 9,661 normal observations (class 0) and 339 failure observations (class 1), a 3.39% failure rate.

The target is `Machine failure`, where 1 indicates the dataset labels an observation as a machine failure and 0 indicates no recorded failure. This label does not imply a verified real-world failure or its cause.

## Feature schema

The model uses these six inputs in this order:

| Order | Feature | Type |
|---:|---|---|
| 0 | `Type` | Categorical: `L`, `M`, or `H` |
| 1 | `Air temperature [K]` | Numeric |
| 2 | `Process temperature [K]` | Numeric |
| 3 | `Rotational speed [rpm]` | Numeric |
| 4 | `Torque [Nm]` | Numeric |
| 5 | `Tool wear [min]` | Numeric |

`UDI`, `Product ID`, `Machine failure`, and failure-mode columns `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are excluded from model inputs. `UDI` may be retained for error inspection only.

## Training and held-out evaluation

`src/models/train_model.py` validates data and uses a stratified 80/20 `train_test_split` with seed 42 (8,000 training rows and 2,000 held-out rows). The train and test partitions contain 7,729/271 and 1,932/68 normal/failure rows respectively. `OneHotEncoder(handle_unknown="ignore")` handles `Type`; `StandardScaler` handles numeric features. Both are within a scikit-learn pipeline fitted on training rows only. `DummyClassifier(strategy="most_frequent")` is trained on the same training split. The deterministic rules are applied to the same held-out rows without fitting. No test-set threshold tuning is performed.

The following values are verified against the current `reports/ml_evaluation.json` and its Markdown counterpart; they are reported artifact results, not a fresh evaluation in this documentation pass. Failure precision, recall, and F1 refer to class 1.

| Held-out method | Accuracy | Failure precision | Failure recall | Failure F1 | Macro-F1 | Balanced accuracy | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier (most frequent) | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.4914 | 0.5000 | 1932 / 0 / 68 / 0 |
| Logistic Regression | 0.8245 | 0.1418 | 0.8235 | 0.2419 | 0.5713 | 0.8240 | 1593 / 339 / 12 / 56 |
| Deterministic screening | 0.7970 | 0.1244 | 0.8235 | 0.2162 | 0.5498 | 0.8098 | 1538 / 394 / 12 / 56 |

The deterministic screening result above is for the held-out set. `reports/deterministic_evaluation.md` also contains a historical evaluation over all 10,000 rows; that is not directly comparable to the held-out results.

## Score meaning and risks

The API returns the class-1 value from `predict_proba`. It is an **uncalibrated model score**, not a calibrated real-world failure probability, confidence guarantee, or measure of machine safety. Class weighting affects the precision/recall trade-off. On the reported held-out set, Logistic Regression produced 339 false positives and 12 false negatives. False positives can trigger unnecessary review; false negatives can miss labelled failures. Neither error type is safe to ignore.

Known limitations:

- The data is a public benchmark; its results do not establish production performance or generalization to a plant, machine population, or future period.
- The dataset has no actual timestamp, so temporal validation and future-time generalization were not measured. A random split may place related observations in both partitions.
- The failure class is rare (3.39% in the supplied file); accuracy alone is misleading.
- The model and deterministic rules have not been validated against a production operating envelope. The repository has no verified upper bounds for sensor inputs; do not infer them from observed minima/maxima.
- Deterministic screening thresholds of 50 Nm torque and 200 minutes tool wear are provisional assumptions, not certified operating limits.
- The score has not been calibrated and no causal explanation, validated uncertainty estimate, or abstention policy is provided.
- No independent external, prospective, or production validation has been performed.

Every output requires qualified human review using the measurements, operating context, data quality, and other evidence. This is not a certified safety system.

## Reproducibility and verification status

From the repository root with the dependencies in `requirements.txt` installed:

```powershell
python -m src.models.train_model
python -m src.evaluation.evaluate_model
python -m pytest tests/ -v --basetemp=.test-tmp -p no:cacheprovider
```

Training regenerates the model and metadata at the artifact paths above. Evaluation writes `reports/ml_evaluation.json` and `reports/ml_evaluation.md`. The saved metadata contains the split, feature list, training time, and runtime library versions. The raw data is not modified by the training pipeline.

Automated backend and frontend checks are recorded in `TEST_REPORT.md`. Three requested observations were manually confirmed by the user in the browser in addition to direct API checks. Browser automation was unavailable; loading-state, network-error, invalid-field UI, and rapid-submission behavior have not been browser-verified. There is no timestamp-based validation or production/system safety evaluation.
