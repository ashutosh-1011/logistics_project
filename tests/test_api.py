import os
import sys
import json
import pytest
from fastapi.testclient import TestClient

# Ensure the project root is on sys.path so `app` is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from app.main import app  # noqa: E402

client = TestClient(app)


VALID_PAYLOAD = {
    "distance_km": 450,
    "hour_of_day": 19,
    "day_of_week": 3,
    "processing_time_mins": 50,
    "hub_encoded": 3,
    "route_encoded": 41,
}


def test_root_endpoint():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "model" in body
    assert "test_auc" in body


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_metadata_endpoint():
    r = client.get("/metadata")
    assert r.status_code == 200
    meta = r.json()
    # Core keys the UI and report rely on
    for key in [
        "model_name", "features", "decision_threshold",
        "cost_matrix", "test_auc",
    ]:
        assert key in meta
    # Threshold must be in (0, 1)
    assert 0 < meta["decision_threshold"] < 1
    # Cost matrix must reflect the FN=5, FP=1 assumption
    assert meta["cost_matrix"]["cost_FN"] == 5
    assert meta["cost_matrix"]["cost_FP"] == 1


def test_predict_valid_returns_probability():
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["late_probability"] <= 1.0
    assert body["prediction"] in ("Late", "On time")
    assert "action" in body and body["action"]


def test_predict_high_risk_shipment_is_late():
    # Long distance, rush hour, slow warehouse -> must cross threshold
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "Late"
    assert body["late_probability"] >= body["threshold"]


def test_predict_low_risk_shipment_is_on_time():
    payload = {
        "distance_km": 30,
        "hour_of_day": 10,
        "day_of_week": 0,
        "processing_time_mins": 5,
        "hub_encoded": 10,
        "route_encoded": 5,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] == "On time"
    assert body["late_probability"] < body["threshold"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},                                                       # empty
        {**VALID_PAYLOAD, "distance_km": -5},                     # negative distance
        {**VALID_PAYLOAD, "hour_of_day": 25},                     # hour out of range
        {**VALID_PAYLOAD, "day_of_week": 9},                      # day out of range
        {**VALID_PAYLOAD, "processing_time_mins": -1},            # negative processing
        {**VALID_PAYLOAD, "distance_km": "far"},                  # wrong type
        {**VALID_PAYLOAD, "hub_encoded": 12},                     # unknown hub
        {**VALID_PAYLOAD, "route_encoded": 49},                   # unknown route
    ],
)
def test_predict_invalid_input_returns_422(bad_payload):
    r = client.post("/predict", json=bad_payload)
    assert r.status_code == 422


def test_predict_extra_field_is_ignored():
    payload = {**VALID_PAYLOAD, "unexpected_field": "should be ignored"}
    r = client.post("/predict", json=payload)
    # Pydantic ignores extra fields by default in v2 when not forbidden
    assert r.status_code == 200