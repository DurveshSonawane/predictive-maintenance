"""FastAPI interface for the saved experimental predictive maintenance model."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from starlette.responses import JSONResponse

from src.preprocessing import FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "data/processed/models/logistic_regression.joblib"
METADATA_PATH = PROJECT_ROOT / "data/processed/models/logistic_regression_metadata.json"
ALLOWED_TYPES = ("L", "M", "H")
HUMAN_REVIEW_WARNING = (
    "Experimental decision support only. This prediction is not a certified "
    "safety system or a confirmed failure; a qualified human must review it."
)


class SensorObservation(BaseModel):
    """One observation, with wire names matching the training feature schema."""

    type_: Literal["L", "M", "H"] = Field(alias="Type")
    air_temperature: float = Field(alias="Air temperature [K]")
    process_temperature: float = Field(alias="Process temperature [K]")
    rotational_speed: float = Field(alias="Rotational speed [rpm]")
    torque: float = Field(alias="Torque [Nm]")
    tool_wear: float = Field(alias="Tool wear [min]")

    @field_validator(
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        mode="before",
    )
    @classmethod
    def require_finite_number(cls, value: Any, info: ValidationInfo) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("must be a JSON number")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError("must be finite")
        if info.field_name in {
            "air_temperature",
            "process_temperature",
            "rotational_speed",
        } and numeric_value <= 0:
            raise ValueError("must be greater than zero")
        if info.field_name in {"torque", "tool_wear"} and numeric_value < 0:
            raise ValueError("must be non-negative")
        return numeric_value

    model_config = ConfigDict(
        extra="forbid",
        validate_by_alias=True,
        validate_by_name=False,
        allow_inf_nan=False,
    )


def load_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load and validate the model and its training metadata."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved model artifact not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Model metadata not found: {METADATA_PATH}")

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("features") != FEATURE_COLUMNS:
        raise ValueError("Model metadata feature order does not match the API schema")
    fitted_features = getattr(model, "feature_names_in_", None)
    if fitted_features is None or list(fitted_features) != FEATURE_COLUMNS:
        raise ValueError("Saved model feature order does not match the API schema")
    classes = list(getattr(model, "classes_", []))
    if classes != [0, 1] or not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Saved model must expose binary classes [0, 1] and predict_proba")
    return model, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup. Keep the service available for health diagnostics if
    # the artifact is missing or invalid; prediction then returns 503.
    try:
        app.state.model, app.state.model_metadata = load_artifacts()
        app.state.model_load_error = None
    except Exception as exc:  # Keep startup diagnostics available on bad artifacts.
        app.state.model = None
        app.state.model_metadata = None
        app.state.model_load_error = str(exc)
    yield


app = FastAPI(
    title="C5SIR Predictive Maintenance API",
    version="1.0.0",
    description="Experimental human-reviewed decision support using the saved Task 1 model.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 details without echoing submitted values such as NaN/Infinity."""
    safe_errors = [
        {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": safe_errors})


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Predictive Maintenance API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    model_loaded = request.app.state.model is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "application_loaded": True,
        "model_loaded": model_loaded,
    }


@app.get("/model/info")
def model_info(request: Request) -> dict[str, Any]:
    metadata = request.app.state.model_metadata
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model metadata is unavailable")
    feature_types = {
        "Type": {"type": "string", "allowed_values": list(ALLOWED_TYPES)},
        **{
            name: {"type": "number", "finite": True}
            for name in FEATURE_COLUMNS[1:]
        },
    }
    return {
        "model_loaded": request.app.state.model is not None,
        "metadata": metadata,
        "feature_schema": [
            {"name": name, "order": index, **feature_types[name]}
            for index, name in enumerate(FEATURE_COLUMNS)
        ],
        "target": metadata.get("target"),
        "output_classes": {"0": "no failure predicted", "1": "failure predicted"},
        "score": "uncalibrated probability estimate for class 1 from predict_proba",
        "human_review_warning": HUMAN_REVIEW_WARNING,
    }


@app.post("/predict")
def predict(observation: SensorObservation, request: Request) -> dict[str, Any]:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model is unavailable")

    ordered_values = observation.model_dump(by_alias=True)
    features = pd.DataFrame(
        [[ordered_values[name] for name in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
    try:
        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]
        classes = list(model.classes_)
        failure_score = float(probabilities[classes.index(1)])
    except Exception as exc:
        # Avoid leaking internal paths or stack details to API clients.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model prediction failed",
        ) from exc

    if prediction not in (0, 1) or not np.isfinite(failure_score):
        raise HTTPException(status_code=500, detail="Model returned an invalid result")
    return {
        "prediction": prediction,
        "prediction_label": "failure predicted" if prediction else "no failure predicted",
        "model_score": {
            "value": failure_score,
            "label": "uncalibrated probability estimate for class 1",
        },
        "human_review_required": True,
        "warning": HUMAN_REVIEW_WARNING,
    }
