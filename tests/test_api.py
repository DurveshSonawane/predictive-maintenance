"""Request validation and response contract tests for the prediction API."""

import json

from fastapi.testclient import TestClient
import pytest

from src.api.app import app
from src.preprocessing import FEATURE_COLUMNS


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def observation():
    return {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }


def test_root_returns_running_message_and_docs_path(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Predictive Maintenance API is running",
        "docs": "/docs",
    }


def test_health_reports_application_and_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "application_loaded": True,
        "model_loaded": True,
    }


def test_model_info_reports_metadata_and_ordered_feature_schema(client):
    response = client.get("/model/info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert [feature["name"] for feature in body["feature_schema"]] == FEATURE_COLUMNS
    assert body["metadata"]["features"] == FEATURE_COLUMNS


def test_valid_prediction_returns_binary_result_and_uncalibrated_score(client, observation):
    response = client.post("/predict", json=observation)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["model_score"]["label"].startswith("uncalibrated")
    assert 0.0 <= body["model_score"]["value"] <= 1.0
    assert body["human_review_required"] is True
    assert "not a certified safety system" in body["warning"]


def test_missing_feature_is_rejected(client, observation):
    del observation["Torque [Nm]"]

    response = client.post("/predict", json=observation)

    assert response.status_code == 422


def test_invalid_categorical_value_is_rejected(client, observation):
    observation["Type"] = "X"

    response = client.post("/predict", json=observation)

    assert response.status_code == 422


def test_malformed_numeric_value_is_rejected(client, observation):
    observation["Torque [Nm]"] = "forty"

    response = client.post("/predict", json=observation)

    assert response.status_code == 422


def test_forbidden_target_or_identifier_fields_are_rejected(client, observation):
    observation["UDI"] = 123

    response = client.post("/predict", json=observation)

    assert response.status_code == 422


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_numeric_value_is_rejected(client, observation, value):
    observation["Torque [Nm]"] = value

    response = client.post(
        "/predict",
        content=json.dumps(observation, allow_nan=True),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_null_body_is_rejected_as_a_validation_error(client):
    response = client.post("/predict", content="null", headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_boolean_numeric_input_is_rejected(client, observation):
    observation["Torque [Nm]"] = True

    response = client.post("/predict", json=observation)

    assert response.status_code == 422


def test_malformed_json_is_rejected_as_a_validation_error(client):
    response = client.post("/predict", content="{bad json", headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_local_frontend_origin_can_make_prediction_requests(client):
    response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "POST" in response.headers["access-control-allow-methods"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Air temperature [K]", 0),
        ("Process temperature [K]", -1),
        ("Rotational speed [rpm]", 0),
        ("Torque [Nm]", -1),
        ("Tool wear [min]", -1),
    ],
)
def test_basic_physical_domain_violations_are_rejected(client, observation, field, value):
    observation[field] = value

    response = client.post("/predict", json=observation)

    assert response.status_code == 422
