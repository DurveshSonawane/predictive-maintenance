"""Validate AI4I data and report quality issues without modifying raw data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

NUMERIC_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

BINARY_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]


def validate_dataset(csv_path: Path) -> dict:
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    issues = []

    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    unexpected_columns = sorted(set(df.columns) - set(EXPECTED_COLUMNS))

    if missing_columns:
        issues.append(
            {
                "severity": "ERROR",
                "issue": "missing_required_columns",
                "details": str(missing_columns),
                "count": len(missing_columns),
            }
        )

    if unexpected_columns:
        issues.append(
            {
                "severity": "INFO",
                "issue": "unexpected_columns",
                "details": str(unexpected_columns),
                "count": len(unexpected_columns),
            }
        )

    if df.empty:
        issues.append(
            {
                "severity": "ERROR",
                "issue": "empty_dataset",
                "details": "No observations found.",
                "count": 0,
            }
        )

    if df.isna().any().any():
        issues.append(
            {
                "severity": "ERROR",
                "issue": "missing_values",
                "details": "Missing values found in one or more columns.",
                "count": int(df.isna().sum().sum()),
            }
        )

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        issues.append(
            {
                "severity": "ERROR",
                "issue": "duplicate_rows",
                "details": "Exact duplicate rows detected.",
                "count": duplicate_rows,
            }
        )

    for column in ["UDI", "Product ID"]:
        if column in df.columns:
            duplicate_ids = int(df[column].duplicated().sum())
            if duplicate_ids:
                issues.append(
                    {
                        "severity": "ERROR",
                        "issue": f"duplicate_{column.lower().replace(' ', '_')}",
                        "details": f"Repeated values in {column}.",
                        "count": duplicate_ids,
                    }
                )

    for column in BINARY_COLUMNS:
        if column in df.columns:
            invalid = ~df[column].isin([0, 1]) & df[column].notna()
            count = int(invalid.sum())
            if count:
                issues.append(
                    {
                        "severity": "ERROR",
                        "issue": f"invalid_binary_values_{column}",
                        "details": "Expected labels 0 or 1.",
                        "count": count,
                    }
                )

    if "Type" in df.columns:
        allowed_types = {"L", "M", "H"}
        invalid = ~df["Type"].isin(allowed_types) & df["Type"].notna()
        count = int(invalid.sum())
        if count:
            issues.append(
                {
                    "severity": "ERROR",
                    "issue": "invalid_type_values",
                    "details": "Expected product types L, M, or H.",
                    "count": count,
                }
            )

    # These are basic physical-domain checks, not claims about
    # manufacturer-specific operating limits.
    domain_checks = {
        "Air temperature [K]": lambda s: s > 0,
        "Process temperature [K]": lambda s: s > 0,
        "Rotational speed [rpm]": lambda s: s > 0,
        "Torque [Nm]": lambda s: s >= 0,
        "Tool wear [min]": lambda s: s >= 0,
    }

    for column, is_valid in domain_checks.items():
        if column in df.columns:
            numeric = pd.to_numeric(df[column], errors="coerce")
            invalid = numeric.isna() | ~np.isfinite(numeric) | ~is_valid(numeric)
            count = int(invalid.sum())
            if count:
                issues.append(
                    {
                        "severity": "ERROR",
                        "issue": f"invalid_measurement_{column}",
                        "details": "Value failed the documented basic domain check.",
                        "count": count,
                    }
                )

    if "Machine failure" in df.columns and df["Machine failure"].notna().all():
        counts = df["Machine failure"].value_counts().to_dict()
        total = len(df)
        failure_count = int(counts.get(1, 0))
        failure_rate = failure_count / total if total else 0.0

        if failure_rate < 0.10:
            issues.append(
                {
                    "severity": "WARNING",
                    "issue": "class_imbalance",
                    "details": (
                        f"Failure class represents {failure_rate:.2%} "
                        "of observations. Use stratified evaluation and "
                        "report minority-class metrics."
                    ),
                    "count": failure_count,
                }
            )

    return {
        "source_file": str(csv_path.resolve()),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": duplicate_rows,
        "status": (
            "FAIL"
            if any(i["severity"] == "ERROR" for i in issues)
            else "PASS_WITH_WARNINGS"
            if any(i["severity"] == "WARNING" for i in issues)
            else "PASS"
        ),
        "issues": issues,
        "raw_data_modified": False,
        "notes": [
            "Validation does not modify the source CSV.",
            "Basic domain checks are not manufacturer operating limits.",
            "No timestamp or staleness check is possible without a timestamp.",
            "Class imbalance is a modelling concern, not a corrupt-data error.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Validate AI4I dataset quality.")
    parser.add_argument("--csv", required=True, help="Path to source CSV")
    args = parser.parse_args()

    result = validate_dataset(Path(args.csv))

    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "data_validation_report.json"
    output_path.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(f"Validation status: {result['status']}")
    print(f"Rows checked: {result['row_count']}")
    print(f"Issues recorded: {len(result['issues'])}")
    print(f"Report: {output_path}")

    for issue in result["issues"]:
        print(f"- {issue['severity']}: {issue['issue']} (count={issue['count']})")


if __name__ == "__main__":
    main()
