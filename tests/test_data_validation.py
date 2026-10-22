import pandas as pd
import pytest

from src.profiling.validate_data import validate_dataset


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "UDI": [1],
        "Product ID": ["P1"],
        "Type": ["L"],
        "Air temperature [K]": [300.0],
        "Process temperature [K]": [310.0],
        "Rotational speed [rpm]": [1500],
        "Torque [Nm]": [40.0],
        "Tool wear [min]": [100],
        "Machine failure": [0],
        "TWF": [0],
        "HDF": [0],
        "PWF": [0],
        "OSF": [0],
        "RNF": [0],
    })


@pytest.mark.parametrize("invalid_value", [float("inf"), float("-inf"), "malformed"])
def test_validator_rejects_nonfinite_and_malformed_measurements(tmp_path, invalid_value):
    frame = valid_frame()
    frame["Torque [Nm]"] = frame["Torque [Nm]"].astype(object)
    frame.loc[0, "Torque [Nm]"] = invalid_value
    csv_path = tmp_path / "input.csv"
    frame.to_csv(csv_path, index=False)

    report = validate_dataset(csv_path)

    issue = next(
        issue for issue in report["issues"]
        if issue["issue"] == "invalid_measurement_Torque [Nm]"
    )
    assert issue["severity"] == "ERROR"
    assert issue["count"] == 1
    assert report["raw_data_modified"] is False


def test_validator_reports_missing_required_column(tmp_path):
    csv_path = tmp_path / "input.csv"
    valid_frame().drop(columns=["Torque [Nm]"]).to_csv(csv_path, index=False)

    report = validate_dataset(csv_path)

    assert report["status"] == "FAIL"
    assert any(issue["issue"] == "missing_required_columns" for issue in report["issues"])
