"""Reusable preprocessing components for the C5SIR Task 1 dataset.

Call :func:`separate_features_target` to validate and select model inputs,
then create a fresh pipeline with :func:`build_preprocessing_pipeline`.
The returned pipeline is deliberately unfitted; fit it on training rows only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


TARGET_COLUMN = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXCLUDED_COLUMNS = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def separate_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate dataset columns and return selected features and binary target.

    The input is not mutated. Extra columns, including identifiers and failure
    mode labels, are ignored because X is selected explicitly from the feature
    allowlist.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    target = data[TARGET_COLUMN]
    if target.isna().any() or not target.isin([0, 1]).all():
        invalid = target[target.isna() | ~target.isin([0, 1])].unique().tolist()
        raise ValueError(
            f"Target '{TARGET_COLUMN}' must contain only binary labels 0 and 1; "
            f"invalid labels: {invalid}"
        )

    features = data.loc[:, FEATURE_COLUMNS].copy()
    type_values = features["Type"].astype("string")
    if type_values.isna().any() or type_values.str.strip().eq("").any():
        raise ValueError("Feature 'Type' contains missing or blank values.")
    unsupported_types = sorted(set(type_values.dropna().tolist()) - {"L", "M", "H"})
    if unsupported_types:
        raise ValueError(
            "Feature 'Type' must contain only the supported values 'L', 'M', or 'H'; "
            f"unsupported values: {unsupported_types}"
        )
    features["Type"] = type_values
    for column in NUMERIC_FEATURES:
        converted = pd.to_numeric(features[column], errors="coerce")
        invalid = converted.isna()
        if invalid.any() or not np.isfinite(converted.to_numpy(dtype=float)).all():
            rows = features.index[invalid].tolist()[:5]
            raise ValueError(
                f"Numeric feature '{column}' contains missing or malformed values; "
                f"sample row indices: {rows}"
            )
        features[column] = converted.astype(float)

    return features, target.copy()


def build_preprocessing_pipeline() -> Pipeline:
    """Create an unfitted categorical/numeric preprocessing pipeline.

    Fit the returned pipeline on training features only. Unknown categorical
    values at transform time are safely ignored by the encoder.
    """
    transformations = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", transformations)])
