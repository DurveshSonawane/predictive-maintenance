"""Train the reproducible AI4I experimental logistic-regression baseline."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import platform

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:  # Support both ``python -m src.models.train_model`` and direct execution.
    from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessing_pipeline, separate_features_target
except ModuleNotFoundError:  # pragma: no cover - used by direct script execution
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessing_pipeline, separate_features_target


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data/raw/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "data/processed/models"
MODEL_PATH = DEFAULT_MODEL_DIR / "logistic_regression.joblib"
METADATA_PATH = DEFAULT_MODEL_DIR / "logistic_regression_metadata.json"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_VERSION = "1.0.0"


def load_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read and validate the input table while retaining UDI for traceability."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"AI4I CSV not found: {path}")
    data = pd.read_csv(path)
    if "UDI" not in data.columns:
        raise ValueError("Required traceability column 'UDI' is missing.")
    separate_features_target(data)  # Validate required columns, values and labels.
    return data


def split_dataset(data: pd.DataFrame):
    """Return X/y and a deterministic stratified 80/20 split; fit nothing here."""
    X, y = separate_features_target(data)
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


def build_model_pipeline() -> Pipeline:
    """Construct the leakage-safe, explainable classifier pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline().named_steps["preprocessor"]),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", random_state=RANDOM_STATE, max_iter=2000
                ),
            ),
        ]
    )


def train_and_save(
    data_path: str | Path = DEFAULT_DATA_PATH,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> dict:
    """Fit dummy and logistic baselines on training rows and save final pipeline."""
    data = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_dataset(data)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    model = build_model_pipeline()
    model.fit(X_train, y_train)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / "logistic_regression.joblib"
    metadata_path = model_dir / "logistic_regression_metadata.json"
    joblib.dump(model, artifact_path)

    metadata = {
        "model_name": "AI4I balanced logistic regression",
        "model_version": MODEL_VERSION,
        "target": TARGET_COLUMN,
        "features": FEATURE_COLUMNS,
        "excluded_predictors": ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"],
        "split": {
            "strategy": "train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
        "preprocessing": {
            "categorical": "OneHotEncoder(handle_unknown='ignore') on Type",
            "numeric": "StandardScaler fitted within training pipeline",
            "classifier": "LogisticRegression(class_weight='balanced', random_state=42, max_iter=2000)",
            "decision_threshold": 0.5,
        },
        "libraries": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "artifacts": {
            "model": str(artifact_path.relative_to(PROJECT_ROOT)) if artifact_path.is_relative_to(PROJECT_ROOT) else str(artifact_path),
            "metadata": str(metadata_path.relative_to(PROJECT_ROOT)) if metadata_path.is_relative_to(PROJECT_ROOT) else str(metadata_path),
        },
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "intended_use": "Experimental offline decision-support baseline requiring human review.",
        "limitations": [
            "Dataset labels do not establish production reliability or future performance.",
            "No actual timestamp is supplied; this random stratified split is not a temporal validation.",
            "Balanced class weights alter the precision/recall trade-off and do not calibrate probabilities.",
            "Not for autonomous maintenance decisions or certified failure prediction.",
        ],
        "baseline": "DummyClassifier(strategy='most_frequent') fitted on the same training split",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    return {"model": model, "dummy": dummy, "metadata": metadata, "X_test": X_test, "y_test": y_test, "artifact_path": artifact_path, "metadata_path": metadata_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    result = train_and_save(args.csv, args.model_dir)
    print(f"Training rows: {result['metadata']['split']['train_rows']}")
    print(f"Held-out test rows: {result['metadata']['split']['test_rows']}")
    print(f"Model artifact: {result['artifact_path']}")
    print(f"Metadata: {result['metadata_path']}")


if __name__ == "__main__":
    main()
