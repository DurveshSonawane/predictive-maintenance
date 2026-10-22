# AI4I ML Baseline Evaluation

## Design

The public AI4I 2020 labelled dataset was split once using a stratified 80/20 split (seed 42). The preprocessing pipeline was fit on training rows only. The held-out set was not used for model or threshold selection. Only Type and five sensor measurements were model inputs; identifiers and failure-mode labels were excluded.

Training actual class counts: `{'0': 7729, '1': 271}`; held-out actual class counts: `{'0': 1932, '1': 68}`.

## Held-out results

| Method | Accuracy | Precision (failure) | Recall (failure) | F1 (failure) | Macro-F1 | Balanced accuracy | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dummy_most_frequent | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.4914 | 0.5000 | 1932 | 0 | 68 | 0 |
| logistic_regression | 0.8245 | 0.1418 | 0.8235 | 0.2419 | 0.5713 | 0.8240 | 1593 | 339 | 12 | 56 |
| deterministic_screening | 0.7970 | 0.1244 | 0.8235 | 0.2162 | 0.5498 | 0.8098 | 1538 | 394 | 12 | 56 |

## Per-class metrics

### dummy_most_frequent

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal (0) | 0.9660 | 1.0000 | 0.9827 | 1932 |
| Failure (1) | 0.0000 | 0.0000 | 0.0000 | 68 |

### logistic_regression

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal (0) | 0.9925 | 0.8245 | 0.9008 | 1932 |
| Failure (1) | 0.1418 | 0.8235 | 0.2419 | 68 |

### deterministic_screening

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal (0) | 0.9923 | 0.7961 | 0.8834 | 1932 |
| Failure (1) | 0.1244 | 0.8235 | 0.2162 | 68 |

## Error inspection

### Logistic regression false positive examples (up to five)

Available: 339; shown: 5.

| UDI | Actual | Predicted | P(failure) | Type | Air K | Process K | RPM | Torque Nm | Wear min |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 2998 | 0 | 1 | 0.9714 | L | 300.50 | 309.80 | 1345.00 | 62.70 | 153.00 |
| 4872 | 0 | 1 | 0.5379 | L | 303.70 | 312.40 | 1513.00 | 40.10 | 135.00 |
| 3859 | 0 | 1 | 0.6802 | L | 302.50 | 311.40 | 1559.00 | 37.60 | 209.00 |
| 6464 | 0 | 1 | 0.8548 | H | 300.50 | 310.00 | 1358.00 | 60.40 | 102.00 |
| 3265 | 0 | 1 | 0.6413 | H | 301.30 | 310.10 | 1455.00 | 44.10 | 188.00 |

Each row is shown because its predicted label differs from its dataset label. This inspection is descriptive and does not establish a causal explanation.

### Logistic regression false negative examples (up to five)

Available: 12; shown: 5.

| UDI | Actual | Predicted | P(failure) | Type | Air K | Process K | RPM | Torque Nm | Wear min |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 9175 | 1 | 0 | 0.2017 | L | 297.80 | 308.90 | 1871.00 | 25.60 | 200.00 |
| 3807 | 1 | 0 | 0.1470 | M | 302.30 | 310.90 | 1360.00 | 44.00 | 67.00 |
| 2672 | 1 | 0 | 0.3113 | M | 299.70 | 309.30 | 1399.00 | 41.90 | 221.00 |
| 4601 | 1 | 0 | 0.4834 | L | 303.00 | 311.00 | 1359.00 | 44.20 | 115.00 |
| 4756 | 1 | 0 | 0.4836 | L | 303.40 | 311.70 | 1295.00 | 51.30 | 51.00 |

Each row is shown because its predicted label differs from its dataset label. This inspection is descriptive and does not establish a causal explanation.

## Deterministic benchmark protocol

The existing historical deterministic report covers all 10,000 labelled observations (TN 7,676, FP 1,985, FN 71, TP 268; accuracy 0.7944, precision 0.1190, recall 0.7906, F1 0.2068). It is not directly comparable with the held-out metrics above. The table separately applies the unchanged prototype rules to the exact same held-out observations as a common-protocol comparison. The 50 Nm torque and 200 minute wear thresholds remain provisional.

## Interpretation, assumptions, and human review

Logistic regression uses balanced class weights. This increases the penalty for errors on the minority failure class and may improve recall while increasing false positives; it does not calibrate probabilities. Accuracy alone is insufficient for the 3.39% positive prevalence. Review precision, recall, macro-F1, balanced accuracy, and confusion counts together.

AI4I is a public labelled benchmark, and its labels do not establish production reliability. The dataset contains no actual timestamp field. This model is an experimental offline decision-support baseline only. Outputs require qualified human review and must not trigger autonomous maintenance, safety, warranty, or certified failure decisions.

## Reproduction

```powershell
python -m src.models.train_model
python -m src.evaluation.evaluate_model
python -m pytest tests/ -v
```

The first command creates `data/processed/models/logistic_regression.joblib` and its metadata. Evaluation recreates the same seeded split and writes `reports/ml_evaluation.json` and this Markdown report.

## Limitations

- The AI4I data is a public labelled benchmark; these results do not establish production reliability or future generalization.
- No actual timestamp is available, so temporal drift and future-time performance are not evaluated.
- The stratified random split may place related operating observations on both sides of the split.
- Class weighting changes the precision/recall trade-off; predicted probabilities should not be treated as calibrated risk.
- The deterministic 50 Nm torque and 200 minute wear thresholds are provisional screening assumptions.
- Every output requires human review; no autonomous maintenance or certified failure decisions are supported.
