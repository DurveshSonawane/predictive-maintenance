"""Evaluate saved AI4I models on the reproducible held-out split."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    from src.models.train_model import DEFAULT_DATA_PATH, DEFAULT_MODEL_DIR, MODEL_PATH, load_dataset, split_dataset
    from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN
    from src.rules.deterministic_baseline import evaluate_observation
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.models.train_model import DEFAULT_DATA_PATH, DEFAULT_MODEL_DIR, MODEL_PATH, load_dataset, split_dataset
    from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN
    from src.rules.deterministic_baseline import evaluate_observation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_JSON = PROJECT_ROOT / "reports/ml_evaluation.json"
REPORT_MARKDOWN = PROJECT_ROOT / "reports/ml_evaluation.md"


def _safe_int_counts(values: pd.Series) -> dict[str, int]:
    return {str(label): int(count) for label, count in values.value_counts().sort_index().items()}


def evaluate_predictions(y_true, y_pred, scores=None) -> dict:
    """Build finite, consistently structured binary and macro metrics."""
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["normal_0", "failure_1"],
        output_dict=True, zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    return {
        "observations": int(len(y_true)),
        "confusion_matrix": {
            "labels": [0, 1],
            "rows_actual_columns_predicted": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "true_negative": int(tn), "false_positive": int(fp),
            "false_negative": int(fn), "true_positive": int(tp),
        },
        "metrics": metrics,
        "per_class": {
            "0": {"precision": float(report["normal_0"]["precision"]), "recall": float(report["normal_0"]["recall"]), "f1": float(report["normal_0"]["f1-score"]), "support": int(report["normal_0"]["support"])},
            "1": {"precision": float(report["failure_1"]["precision"]), "recall": float(report["failure_1"]["recall"]), "f1": float(report["failure_1"]["f1-score"]), "support": int(report["failure_1"]["support"])},
        },
        "classification_report": report,
        "false_positive_count": int(fp),
        "false_negative_count": int(fn),
        "predicted_class_distribution": _safe_int_counts(pd.Series(y_pred)),
        "actual_class_distribution": _safe_int_counts(pd.Series(y_true)),
        "scores_available": scores is not None,
    }


def inspect_errors(
    frame: pd.DataFrame, y_true, y_pred, scores=None, limit: int = 5
) -> dict:
    """Return traceable FP/FN examples; entries describe model behavior, not causes."""
    records = frame.reset_index(drop=True).copy()
    records["actual_label"] = list(y_true)
    records["predicted_label"] = list(y_pred)
    records["predicted_probability_failure"] = list(scores) if scores is not None else [None] * len(records)
    records["error_type"] = ""
    records.loc[(records.actual_label == 0) & (records.predicted_label == 1), "error_type"] = "false_positive"
    records.loc[(records.actual_label == 1) & (records.predicted_label == 0), "error_type"] = "false_negative"
    inspected = {}
    for kind in ("false_positive", "false_negative"):
        selected = records.loc[records.error_type == kind].head(limit)
        items = []
        for _, row in selected.iterrows():
            items.append({
                "UDI": int(row["UDI"]), "actual_label": int(row.actual_label),
                "predicted_label": int(row.predicted_label),
                "predicted_probability_failure": None if pd.isna(row.predicted_probability_failure) else float(row.predicted_probability_failure),
                "features": {feature: (str(row[feature]) if feature == "Type" else float(row[feature])) for feature in FEATURE_COLUMNS},
                "inspection_note": "Selected for manual review because the predicted label differs from the supplied dataset label; this record does not establish a causal explanation.",
            })
        inspected[kind] = {"available": int((records.error_type == kind).sum()), "examples": items}
    return inspected


def evaluate(data_path: str | Path = DEFAULT_DATA_PATH, model_path: str | Path = MODEL_PATH) -> dict:
    """Evaluate dummy, saved logistic model, and rules on exactly the same test rows."""
    data = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_dataset(data)
    test_positions = X_test.index
    model = joblib.load(model_path)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    model_pred = model.predict(X_test).astype(int)
    model_scores = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    dummy_pred = dummy.predict(X_test).astype(int)
    dummy_scores = dummy.predict_proba(X_test)[:, 1] if hasattr(dummy, "predict_proba") else None

    # Apply the existing unmodified deterministic screening rules on these same held-out rows.
    test_rows = data.loc[test_positions]
    rule_pred = [int(evaluate_observation(row.to_dict())["screening_flag"]) for _, row in test_rows.iterrows()]

    results = {
        "evaluation_type": "stratified_random_held_out_test",
        "positive_label": f"{TARGET_COLUMN} = 1",
        "rows": int(len(y_test)),
        "training_set_actual_class_distribution": _safe_int_counts(y_train),
        "test_set_actual_class_distribution": _safe_int_counts(y_test),
        "test_set_predicted_class_distribution": {
            "dummy": _safe_int_counts(pd.Series(dummy_pred)),
            "logistic_regression": _safe_int_counts(pd.Series(model_pred)),
            "deterministic_screening": _safe_int_counts(pd.Series(rule_pred)),
        },
        "protocol": {
            "split": "80/20 stratified train/test split, random_state=42",
            "model_selection": "No model or decision threshold selection on held-out test set; default classifier threshold 0.5.",
            "preprocessing": "Pipeline fitted on training rows only.",
            "deterministic": "Existing prototype rules applied without fitting to the same held-out rows.",
            "historical_rule_report": "Earlier report evaluates rules on all 10,000 labelled rows and is not an apples-to-apples comparison with this held-out test evaluation.",
        },
        "models": {},
        "error_inspection": {},
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "The AI4I data is a public labelled benchmark; these results do not establish production reliability or future generalization.",
            "No actual timestamp is available, so temporal drift and future-time performance are not evaluated.",
            "The stratified random split may place related operating observations on both sides of the split.",
            "Class weighting changes the precision/recall trade-off; predicted probabilities should not be treated as calibrated risk.",
            "The deterministic 50 Nm torque and 200 minute wear thresholds are provisional screening assumptions.",
            "Every output requires human review; no autonomous maintenance or certified failure decisions are supported.",
        ],
    }
    for name, pred, scores in (
        ("dummy_most_frequent", dummy_pred, dummy_scores),
        ("logistic_regression", model_pred, model_scores),
        ("deterministic_screening", rule_pred, None),
    ):
        results["models"][name] = evaluate_predictions(y_test, pred, scores)
        results["error_inspection"][name] = inspect_errors(test_rows, y_test, pred, scores)
    return results


def write_reports(results: dict, json_path: str | Path = REPORT_JSON, markdown_path: str | Path = REPORT_MARKDOWN) -> None:
    json_path, markdown_path = Path(json_path), Path(markdown_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    model_names = ("dummy_most_frequent", "logistic_regression", "deterministic_screening")
    lines = [
        "# AI4I ML Baseline Evaluation", "", "## Design", "",
        "The public AI4I 2020 labelled dataset was split once using a stratified 80/20 split (seed 42). The preprocessing pipeline was fit on training rows only. The held-out set was not used for model or threshold selection. Only Type and five sensor measurements were model inputs; identifiers and failure-mode labels were excluded.", "",
        f"Training actual class counts: `{results['training_set_actual_class_distribution']}`; held-out actual class counts: `{results['test_set_actual_class_distribution']}`.", "",
        "## Held-out results", "",
        "| Method | Accuracy | Precision (failure) | Recall (failure) | F1 (failure) | Macro-F1 | Balanced accuracy | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in model_names:
        entry = results["models"][name]
        m, cm = entry["metrics"], entry["confusion_matrix"]
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {cm['true_negative']} | {cm['false_positive']} | {cm['false_negative']} | {cm['true_positive']} |")
    lines += ["", "## Per-class metrics", ""]
    for name in model_names:
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Class | Precision | Recall | F1 | Support |")
        lines.append("|---|---:|---:|---:|---:|")
        for cls, label in (("0", "Normal (0)"), ("1", "Failure (1)")):
            p = results["models"][name]["per_class"][cls]
            lines.append(f"| {label} | {p['precision']:.4f} | {p['recall']:.4f} | {p['f1']:.4f} | {p['support']} |")
        lines.append("")
    lines += ["## Error inspection", ""]
    for name in ("logistic_regression",):
        for kind in ("false_positive", "false_negative"):
            bucket = results["error_inspection"][name][kind]
            lines += [f"### Logistic regression {kind.replace('_', ' ')} examples (up to five)", "", f"Available: {bucket['available']}; shown: {len(bucket['examples'])}.", ""]
            if bucket["examples"]:
                lines += ["| UDI | Actual | Predicted | P(failure) | Type | Air K | Process K | RPM | Torque Nm | Wear min |", "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
                for ex in bucket["examples"]:
                    f = ex["features"]
                    lines.append(f"| {ex['UDI']} | {ex['actual_label']} | {ex['predicted_label']} | {ex['predicted_probability_failure']:.4f} | {f['Type']} | {f['Air temperature [K]']:.2f} | {f['Process temperature [K]']:.2f} | {f['Rotational speed [rpm]']:.2f} | {f['Torque [Nm]']:.2f} | {f['Tool wear [min]']:.2f} |")
                lines.append("")
            lines.append("Each row is shown because its predicted label differs from its dataset label. This inspection is descriptive and does not establish a causal explanation.")
            lines.append("")
    lines += [
        "## Deterministic benchmark protocol", "",
        "The existing historical deterministic report covers all 10,000 labelled observations (TN 7,676, FP 1,985, FN 71, TP 268; accuracy 0.7944, precision 0.1190, recall 0.7906, F1 0.2068). It is not directly comparable with the held-out metrics above. The table separately applies the unchanged prototype rules to the exact same held-out observations as a common-protocol comparison. The 50 Nm torque and 200 minute wear thresholds remain provisional.", "",
        "## Interpretation, assumptions, and human review", "",
        "Logistic regression uses balanced class weights. This increases the penalty for errors on the minority failure class and may improve recall while increasing false positives; it does not calibrate probabilities. Accuracy alone is insufficient for the 3.39% positive prevalence. Review precision, recall, macro-F1, balanced accuracy, and confusion counts together.", "",
        "AI4I is a public labelled benchmark, and its labels do not establish production reliability. The dataset contains no actual timestamp field. This model is an experimental offline decision-support baseline only. Outputs require qualified human review and must not trigger autonomous maintenance, safety, warranty, or certified failure decisions.", "",
        "## Reproduction", "", "```powershell", "python -m src.models.train_model", "python -m src.evaluation.evaluate_model", "python -m pytest tests/ -v", "```", "",
        "The first command creates `data/processed/models/logistic_regression.joblib` and its metadata. Evaluation recreates the same seeded split and writes `reports/ml_evaluation.json` and this Markdown report.", "",
        "## Limitations", "",
    ]
    lines.extend(f"- {item}" for item in results["limitations"])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--json", type=Path, default=REPORT_JSON)
    parser.add_argument("--markdown", type=Path, default=REPORT_MARKDOWN)
    args = parser.parse_args()
    results = evaluate(args.csv, args.model)
    write_reports(results, args.json, args.markdown)
    print(f"Held-out rows: {results['rows']}")
    for name, entry in results["models"].items():
        m = entry["metrics"]
        print(f"{name}: accuracy={m['accuracy']:.4f}, precision={m['precision']:.4f}, recall={m['recall']:.4f}, F1={m['f1']:.4f}, macro-F1={m['macro_f1']:.4f}, balanced-accuracy={m['balanced_accuracy']:.4f}")
        cm = entry["confusion_matrix"]
        print(f"  TN={cm['true_negative']} FP={cm['false_positive']} FN={cm['false_negative']} TP={cm['true_positive']}")
    print(f"JSON report: {args.json}")
    print(f"Markdown report: {args.markdown}")


if __name__ == "__main__":
    main()
