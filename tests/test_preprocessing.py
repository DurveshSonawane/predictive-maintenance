import hashlib
from pathlib import Path
import unittest

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import (
    EXCLUDED_COLUMNS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessing_pipeline,
    separate_features_target,
)


RAW_DATASET = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "ai4i+2020+predictive+maintenance+dataset"
    / "ai4i2020.csv"
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "UDI": [1, 2, 3],
            "Product ID": ["M1", "M2", "M3"],
            "Type": ["L", "M", "H"],
            "Air temperature [K]": [298.1, 300.0, 301.2],
            "Process temperature [K]": [308.6, 310.0, 311.1],
            "Rotational speed [rpm]": [1551, 1500, 1400],
            "Torque [Nm]": [42.8, 40.0, 50.1],
            "Tool wear [min]": [0, 100, 200],
            "Machine failure": [0, 1, 0],
            "TWF": [0, 1, 0],
            "HDF": [0, 0, 0],
            "PWF": [0, 1, 0],
            "OSF": [0, 0, 0],
            "RNF": [0, 0, 0],
        }
    )


class TestPreprocessing(unittest.TestCase):
    def test_features_and_target_are_separated(self):
        X, y = separate_features_target(sample_frame())

        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(y.name, TARGET_COLUMN)
        self.assertEqual(y.tolist(), [0, 1, 0])
        self.assertNotIn(TARGET_COLUMN, X.columns)

    def test_identifier_and_failure_mode_columns_are_excluded(self):
        X, _ = separate_features_target(sample_frame())

        self.assertTrue(set(EXCLUDED_COLUMNS).isdisjoint(X.columns))
        self.assertEqual(len(X.columns), 6)

    def test_pipeline_transforms_to_expected_dimensions(self):
        X, _ = separate_features_target(sample_frame())
        pipeline = build_preprocessing_pipeline()

        self.assertIsInstance(pipeline, Pipeline)
        self.assertIsInstance(pipeline.named_steps["preprocessor"], ColumnTransformer)
        self.assertFalse(hasattr(pipeline, "transformers_"))
        pipeline.fit(X)
        transformed = pipeline.transform(X)

        self.assertEqual(transformed.shape, (3, 8))
        transformer = pipeline.named_steps["preprocessor"]
        self.assertIsInstance(transformer.named_transformers_["categorical"], OneHotEncoder)
        self.assertEqual(
            transformer.named_transformers_["categorical"].handle_unknown,
            "ignore",
        )
        self.assertIsInstance(transformer.named_transformers_["numeric"], StandardScaler)

    def test_missing_required_column_raises_clear_error(self):
        frame = sample_frame().drop(columns=["Torque [Nm]"])

        with self.assertRaisesRegex(ValueError, "Missing required columns.*Torque"):
            separate_features_target(frame)

    def test_invalid_target_labels_raise_clear_error(self):
        frame = sample_frame()
        frame.loc[0, TARGET_COLUMN] = 2

        with self.assertRaisesRegex(ValueError, "binary labels 0 and 1"):
            separate_features_target(frame)

    def test_unknown_category_is_ignored_during_transform(self):
        X, _ = separate_features_target(sample_frame())
        pipeline = build_preprocessing_pipeline().fit(X)
        unknown = X.iloc[[0]].copy()
        unknown.loc[:, "Type"] = "Z"

        transformed = pipeline.transform(unknown)

        self.assertEqual(transformed.shape, (1, 8))

    def test_raw_dataset_bytes_remain_unchanged(self):
        self.assertTrue(RAW_DATASET.is_file(), f"Dataset not found: {RAW_DATASET}")
        before = hashlib.sha256(RAW_DATASET.read_bytes()).hexdigest()
        frame = pd.read_csv(RAW_DATASET)
        separate_features_target(frame)
        after = hashlib.sha256(RAW_DATASET.read_bytes()).hexdigest()

        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
