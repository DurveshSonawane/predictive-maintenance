"""Profile the AI4I dataset without modifying the raw source."""

import argparse
import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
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


def profile_dataset(csv_path: Path) -> dict:
    """Return a reproducible profile of the supplied CSV."""
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("CSV contains no observations.")

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    numeric_columns = df.select_dtypes(include="number").columns

    profile = {
        "source_file": str(csv_path.resolve()),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "udi_unique": bool(df["UDI"].is_unique),
        "product_id_unique": bool(df["Product ID"].is_unique),
        "columns": [],
        "target_distribution": {
            str(key): int(value)
            for key, value in df["Machine failure"].value_counts(dropna=False).items()
        },
        "numeric_summary": json.loads(df[numeric_columns].describe().to_json()),
        "native_timestamp_present": any(
            "timestamp" in str(col).lower() or "datetime" in str(col).lower()
            for col in df.columns
        ),
    }

    for column in df.columns:
        profile["columns"].append(
            {
                "name": str(column),
                "dtype": str(df[column].dtype),
                "missing_count": int(df[column].isna().sum()),
                "unique_count": int(df[column].nunique(dropna=True)),
            }
        )

    return profile


def write_report(profile: dict, output_dir: Path) -> None:
    """Write JSON and Markdown profiling reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "data_quality_profile.json"
    report_path = output_dir / "data_quality_report.md"

    json_path.write_text(
        json.dumps(profile, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    lines = [
        "# Data Quality Report",
        "",
        "## Dataset overview",
        "",
        f"- Source: `{profile['source_file']}`",
        f"- Observations: {profile['row_count']}",
        f"- Columns: {profile['column_count']}",
        f"- Missing cells: {profile['missing_cells']}",
        f"- Duplicate rows: {profile['duplicate_rows']}",
        f"- UDI unique: {profile['udi_unique']}",
        f"- Product ID unique: {profile['product_id_unique']}",
        f"- Native timestamp present: {profile['native_timestamp_present']}",
        "",
        "## Machine failure distribution",
        "",
        "| Label | Count |",
        "|---|---:|",
    ]

    for label, count in profile["target_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(
        [
            "",
            "## Column profile",
            "",
            "| Column | Data type | Missing | Unique |",
            "|---|---|---:|---:|",
        ]
    )

    for column in profile["columns"]:
        lines.append(
            f"| {column['name']} | {column['dtype']} | "
            f"{column['missing_count']} | {column['unique_count']} |"
        )

    lines.extend(
        [
            "",
            "## Limitations and follow-up checks",
            "",
            "- This report describes the source file at profiling time.",
            "- The original CSV is not modified.",
            "- No native event timestamp is present; timestamp validation "
            "requires separate test fixtures.",
            "- Statistical outliers are not automatically invalid readings.",
            "- Measurement range limits must be justified and documented.",
            "- Class imbalance must be considered during ML evaluation.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Profile JSON: {json_path}")
    print(f"Quality report: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile the AI4I predictive-maintenance dataset."
    )
    parser.add_argument("--csv", required=True, help="Path to source CSV")
    args = parser.parse_args()

    profile = profile_dataset(Path(args.csv))
    write_report(profile, Path("reports"))

    print(f"Rows: {profile['row_count']}")
    print(f"Columns: {profile['column_count']}")
    print(f"Missing cells: {profile['missing_cells']}")
    print(f"Duplicate rows: {profile['duplicate_rows']}")


if __name__ == "__main__":
    main()
