# Deterministic Baseline Evaluation

## Evaluation setup

- Observations: 10000
- Rule version: prototype-1.0
- Positive label: Machine failure = 1
- Interpretation: screening flags compared with dataset labels

## Confusion matrix

| | Actual normal (0) | Actual failure (1) |
|---|---:|---:|
| Flagged by rules (1) | 1985 | 268 |
| Not flagged by rules (0) | 7676 | 71 |

## Metrics

| Metric | Value |
|---|---:|
| Accuracy | 0.7944 |
| Precision | 0.1190 |
| Recall | 0.7906 |
| F1 score | 0.2068 |

## Limitations

- Rule thresholds are provisional prototype assumptions.
- Evaluation on this dataset does not establish future or production performance.
- A screening flag is not a confirmed failure prediction.
- Results depend on thresholds and dataset characteristics.
