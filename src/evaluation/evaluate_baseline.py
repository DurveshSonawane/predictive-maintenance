"""Evaluate deterministic screening flags against dataset labels."""

import json
from numbers import Integral
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


DATA_PATH = Path("data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv")
PREDICTIONS_PATH = Path("data/processed/deterministic_baseline.jsonl")
REPORT_PATH = Path("reports/deterministic_evaluation.json")
MARKDOWN_PATH = Path("reports/deterministic_evaluation.md")


def validated_labels(data: pd.DataFrame, predictions: pd.DataFrame):
    """Validate target values and prediction traceability before scoring."""
    if len(data) != len(predictions):
        raise ValueError("Dataset and prediction row counts differ; evaluation stopped.")
    if "Machine failure" not in data.columns:
        raise ValueError("Machine failure target column is missing.")
    if "UDI" not in data.columns or "source_udi" not in predictions.columns:
        raise ValueError("UDI traceability is required to align deterministic predictions.")
    if (
        predictions["source_udi"].isna().any()
        or predictions["source_udi"].tolist() != data["UDI"].tolist()
    ):
        raise ValueError("Prediction UDI values or order do not match the dataset; evaluation stopped.")
    if "screening_flag" not in predictions.columns:
        raise ValueError("screening_flag is missing from baseline results.")
    flags = predictions["screening_flag"].tolist()
    if any(
        not isinstance(value, (bool, Integral)) or int(value) not in (0, 1)
        for value in flags
    ):
        raise ValueError("screening_flag must contain only boolean or binary 0/1 values.")
    if (
        data["Machine failure"].isna().any()
        or not data["Machine failure"].isin([0, 1]).all()
    ):
        raise ValueError("Machine failure must contain only nonmissing binary labels 0 or 1.")
    return (
        data["Machine failure"].astype(int),
        pd.Series(flags, index=data.index).astype(int),
    )


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Baseline results not found: {PREDICTIONS_PATH}. "
            "Run the deterministic baseline first."
        )

    df = pd.read_csv(DATA_PATH)
    predictions_df = pd.read_json(PREDICTIONS_PATH, lines=True)

    y_true, y_pred = validated_labels(df, predictions_df)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    report = {
        "evaluation_type": "deterministic_rule_screening",
        "rule_version": "prototype-1.0",
        "observations": int(len(df)),
        "positive_label": "Machine failure = 1",
        "screening_flag_is_failure_prediction": False,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "metrics": {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        },
        "limitations": [
            "Rule thresholds are provisional prototype assumptions.",
            "This is an evaluation on the supplied labelled dataset, "
            "not evidence of future or production performance.",
            "A screening flag is not a confirmed failure prediction.",
            "Results depend on the selected thresholds and dataset.",
        ],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    cm = report["confusion_matrix"]
    metrics = report["metrics"]

    markdown = f"""# Deterministic Baseline Evaluation

## Evaluation setup

- Observations: {len(df)}
- Rule version: prototype-1.0
- Positive label: Machine failure = 1
- Interpretation: screening flags compared with dataset labels

## Confusion matrix

| | Actual normal (0) | Actual failure (1) |
|---|---:|---:|
| Flagged by rules (1) | {cm["false_positive"]} | {cm["true_positive"]} |
| Not flagged by rules (0) | {cm["true_negative"]} | {cm["false_negative"]} |

## Metrics

| Metric | Value |
|---|---:|
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1 score | {metrics["f1"]:.4f} |

## Limitations

- Rule thresholds are provisional prototype assumptions.
- Evaluation on this dataset does not establish future or production performance.
- A screening flag is not a confirmed failure prediction.
- Results depend on thresholds and dataset characteristics.
"""

    MARKDOWN_PATH.write_text(markdown, encoding="utf-8")

    print(f"Observations evaluated: {len(df)}")
    print("Confusion matrix (TN, FP, FN, TP):", tn, fp, fn, tp)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 score:  {metrics['f1']:.4f}")
    print(f"JSON report: {REPORT_PATH}")
    print(f"Markdown report: {MARKDOWN_PATH}")


if __name__ == "__main__":
    main()
