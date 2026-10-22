"""Transparent, human-supervised deterministic screening baseline.

Thresholds below are prototype screening assumptions, not certified
manufacturer limits or validated machine-failure thresholds.
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd


# Explicit prototype thresholds; document and evaluate before use.
PROTOTYPE_THRESHOLDS = {
    "torque_high_nm": 50.0,
    "tool_wear_high_min": 200.0,
}

REQUIRED_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def evaluate_observation(row: dict) -> dict:
    """Evaluate one observation and return traceable rule results."""
    triggered_rules = []
    review_reasons = []

    # Validate required measurements.
    for column in REQUIRED_COLUMNS:
        value = row.get(column)

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            numeric_value = None

        if numeric_value is None or pd.isna(numeric_value):
            triggered_rules.append("DQ_MISSING_OR_MALFORMED")
            review_reasons.append(f"Missing or malformed measurement: {column}")
            continue

        if not math.isfinite(numeric_value):
            triggered_rules.append("DQ_INVALID_NONFINITE")
            review_reasons.append(f"Non-finite measurement: {column}")
            continue

        if (
            column
            in [
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
            ]
            and numeric_value <= 0
        ):
            triggered_rules.append("DQ_INVALID_NONPOSITIVE")
            review_reasons.append(f"Non-positive value for {column}")

        if column in ["Torque [Nm]", "Tool wear [min]"] and numeric_value < 0:
            triggered_rules.append("DQ_INVALID_NEGATIVE")
            review_reasons.append(f"Negative value for {column}")

    # Only apply threshold rules when the corresponding value is valid.
    try:
        torque = float(row.get("Torque [Nm]"))
        if math.isfinite(torque) and torque >= PROTOTYPE_THRESHOLDS["torque_high_nm"]:
            triggered_rules.append("SCR_TORQUE_HIGH")
            review_reasons.append("Torque reached the prototype screening threshold.")
    except (TypeError, ValueError):
        pass

    try:
        wear = float(row.get("Tool wear [min]"))
        if math.isfinite(wear) and wear >= PROTOTYPE_THRESHOLDS["tool_wear_high_min"]:
            triggered_rules.append("SCR_TOOL_WEAR_HIGH")
            review_reasons.append(
                "Tool wear reached the prototype screening threshold."
            )
    except (TypeError, ValueError):
        pass

    # De-duplicate rule IDs while preserving order.
    triggered_rules = list(dict.fromkeys(triggered_rules))

    return {
        "rule_version": "prototype-1.0",
        "triggered_rules": triggered_rules,
        "screening_flag": bool(triggered_rules),
        "human_review_required": bool(triggered_rules),
        "review_reasons": review_reasons,
        "thresholds": PROTOTYPE_THRESHOLDS,
        "is_certified_failure_prediction": False,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run deterministic screening on AI4I observations."
    )
    parser.add_argument("--csv", required=True, help="Source CSV path")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    results = []
    for index, row in df.iterrows():
        result = evaluate_observation(row.to_dict())
        result["row_number"] = int(index + 1)
        result["source_udi"] = int(row["UDI"]) if "UDI" in df.columns else None
        results.append(result)

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "deterministic_baseline.jsonl"
    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, allow_nan=False) + "\n")

    flagged = sum(result["screening_flag"] for result in results)

    summary = {
        "rule_version": "prototype-1.0",
        "observations_processed": len(results),
        "observations_flagged_for_review": flagged,
        "observations_not_flagged": len(results) - flagged,
        "thresholds": PROTOTYPE_THRESHOLDS,
        "raw_data_modified": False,
        "interpretation": (
            "Screening flags indicate a prototype rule trigger, not "
            "a confirmed or predicted machine failure."
        ),
    }

    summary_path = Path("reports/deterministic_baseline_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Observations processed: {len(results)}")
    print(f"Flagged for human review: {flagged}")
    print(f"Results: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
