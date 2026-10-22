"""Tests for production model training and evaluation code paths."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluation.evaluate_model import evaluate_predictions, inspect_errors
from src.models.train_model import (
    build_model_pipeline,
    load_dataset,
    split_dataset,
    train_and_save,
)
from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, separate_features_target


def frame(n: int = 40) -> pd.DataFrame:
    target = [0] * (n - n // 4) + [1] * (n // 4)
    return pd.DataFrame({
        "UDI": range(1, n + 1),
        "Product ID": [f"P{i}" for i in range(n)],
        "Type": ["L", "M", "H", "L"] * (n // 4),
        "Air temperature [K]": np.linspace(298, 302, n),
        "Process temperature [K]": np.linspace(308, 312, n),
        "Rotational speed [rpm]": np.linspace(1300, 1800, n),
        "Torque [Nm]": np.linspace(30, 65, n),
        "Tool wear [min]": np.linspace(0, 250, n),
        TARGET_COLUMN: target,
        "TWF": target,
        "HDF": [0] * n,
        "PWF": [0] * n,
        "OSF": [0] * n,
        "RNF": [0] * n,
    })


def test_allowlist_excludes_identifiers_target_and_failure_modes():
    X, _ = separate_features_target(frame())
    assert list(X.columns) == FEATURE_COLUMNS
    assert not {"UDI", "Product ID", TARGET_COLUMN, "TWF", "HDF", "PWF", "OSF", "RNF"} & set(X.columns)


def test_target_validation_rejects_missing_and_nonbinary_labels():
    data = frame()
    data.loc[0, TARGET_COLUMN] = 2
    with pytest.raises(ValueError, match="binary labels"):
        separate_features_target(data)
    data = frame()
    data.loc[0, TARGET_COLUMN] = np.nan
    with pytest.raises(ValueError, match="binary labels"):
        separate_features_target(data)


@pytest.mark.parametrize("bad_value", [None, "invalid", np.inf])
def test_required_numeric_inputs_reject_missing_malformed_and_infinite(bad_value):
    data = frame()
    data["Torque [Nm]"] = data["Torque [Nm]"].astype(object)
    data.loc[0, "Torque [Nm]"] = bad_value
    with pytest.raises(ValueError, match="Torque"):
        separate_features_target(data)


def test_load_rejects_missing_required_columns(tmp_path):
    path = tmp_path / "bad.csv"
    frame().drop(columns=["Tool wear [min]"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_dataset(path)


def test_required_categorical_input_rejects_blank_value():
    data = frame()
    data["Type"] = data["Type"].astype(object)
    data.loc[0, "Type"] = "  "
    with pytest.raises(ValueError, match="Type.*blank"):
        separate_features_target(data)


def test_training_input_rejects_type_values_outside_api_contract():
    data = frame()
    data.loc[0, "Type"] = "X"
    with pytest.raises(ValueError, match="Type.*supported values"):
        separate_features_target(data)


def test_split_is_reproducible_stratified_and_traceable():
    data = frame(80)
    split_a = split_dataset(data)
    split_b = split_dataset(data)
    Xa, Xb, ya, yb = split_a
    assert Xa.index.tolist() == split_b[0].index.tolist()
    assert Xb.index.tolist() == split_b[1].index.tolist()
    assert len(Xb) == 16
    assert yb.value_counts().sort_index().tolist() == [12, 4]
    assert ya.value_counts(normalize=True).round(6).tolist() == [0.75, 0.25]
    assert set(Xa.columns) == set(FEATURE_COLUMNS)


def test_preprocessing_is_fitted_only_by_pipeline_fit_on_training_rows():
    data = frame()
    X_train, X_test, _, _ = split_dataset(data)
    model = build_model_pipeline().fit(X_train, data.loc[X_train.index, TARGET_COLUMN])
    scaler = model.named_steps["preprocessor"].named_transformers_["numeric"]
    assert np.allclose(scaler.mean_, X_train[[
        "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
        "Torque [Nm]", "Tool wear [min]",
    ]].mean().to_numpy())
    assert not np.allclose(scaler.mean_, data[scaler.feature_names_in_].mean().to_numpy())
    X_unseen = X_test.iloc[:1].copy()
    X_unseen.loc[:, "Type"] = "UNSEEN"
    assert model.predict(X_unseen).shape == (1,)


def test_fit_artifacts_reload_and_predictions_are_reproducible(tmp_path):
    csv = tmp_path / "sample.csv"
    frame().to_csv(csv, index=False)
    result = train_and_save(csv, tmp_path / "models")
    loaded = joblib.load(result["artifact_path"])
    assert result["metadata_path"].is_file()
    assert result["metadata"]["features"] == FEATURE_COLUMNS
    assert result["metadata"]["split"]["train_rows"] == 32
    assert np.array_equal(result["model"].predict(result["X_test"]), loaded.predict(result["X_test"]))
    assert np.all(np.isfinite(loaded.predict_proba(result["X_test"])))


def test_metrics_are_finite_structured_and_confusion_counts_consistent():
    result = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.7, 0.4, 0.9])
    cm = result["confusion_matrix"]
    assert cm["rows_actual_columns_predicted"] == [[1, 1], [1, 1]]
    assert cm["false_positive"] == result["false_positive_count"] == 1
    assert cm["false_negative"] == result["false_negative_count"] == 1
    assert result["per_class"]["1"]["support"] == 2
    assert all(np.isfinite(value) for value in result["metrics"].values())


def test_error_inspection_contains_udi_features_scores_and_both_error_types():
    data = frame(8)
    actual = [0, 0, 0, 0, 1, 1, 1, 1]
    predicted = [1, 1, 0, 0, 0, 0, 1, 1]
    inspected = inspect_errors(data, actual, predicted, [0.7, 0.8, 0.2, 0.1, 0.3, 0.4, 0.8, 0.9])
    fp = inspected["false_positive"]["examples"][0]
    fn = inspected["false_negative"]["examples"][0]
    assert inspected["false_positive"]["available"] == 2
    assert inspected["false_negative"]["available"] == 2
    assert fp["UDI"] == 1 and fp["predicted_probability_failure"] == 0.7
    assert fn["actual_label"] == 1 and fn["predicted_label"] == 0
    assert set(fp["features"]) == set(FEATURE_COLUMNS)
    assert "does not establish" in fp["inspection_note"]
