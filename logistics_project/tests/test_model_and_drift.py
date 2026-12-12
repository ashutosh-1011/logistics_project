import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.main import app  # noqa: E402
from monitoring.drift import build_reference, check_drift  # noqa: E402

client = TestClient(app)
MODEL_DIR = os.path.join(ROOT, "app", "model")
PAYLOAD = {"distance_km": 450, "hour_of_day": 19, "day_of_week": 3,
           "processing_time_mins": 50, "hub_encoded": 3, "route_encoded": 41}


# ---- model artifact / feature contract ----
def test_feature_list_matches_metadata():
    import json
    feats = joblib.load(os.path.join(MODEL_DIR, "model_features.pkl"))
    meta = json.load(open(os.path.join(MODEL_DIR, "model_metadata.json")))
    assert list(feats) == meta["features"]


def test_model_outputs_valid_probabilities_on_random_inputs():
    model = joblib.load(os.path.join(MODEL_DIR, "logistics_model.pkl"))
    feats = joblib.load(os.path.join(MODEL_DIR, "model_features.pkl"))
    rng = np.random.default_rng(1)
    X = pd.DataFrame({
        "distance_km": rng.uniform(0, 2000, 200), "hour_of_day": rng.integers(0, 24, 200),
        "day_of_week": rng.integers(0, 7, 200), "processing_time_mins": rng.uniform(0, 600, 200),
        "hub_encoded": rng.integers(0, 12, 200), "route_encoded": rng.integers(0, 100, 200),
    })[feats]
    p = model.predict_proba(X)[:, 1]
    assert p.shape == (200,) and np.all((p >= 0) & (p <= 1)) and not np.isnan(p).any()


def test_prediction_is_deterministic():
    a = client.post("/predict", json=PAYLOAD).json()["late_probability"]
    b = client.post("/predict", json=PAYLOAD).json()["late_probability"]
    assert a == b


def test_prediction_matches_threshold_rule():
    body = client.post("/predict", json=PAYLOAD).json()
    assert (body["prediction"] == "Late") == (body["late_probability"] >= body["threshold"])


# ---- explanations ----
def test_explain_returns_one_value_per_feature_and_reconstructs_probability():
    body = client.post("/explain", json=PAYLOAD).json()
    assert set(body["contributions"]) == set(PAYLOAD)
    logit = body["base_value_logodds"] + sum(body["contributions"].values())
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(body["late_probability"], abs=2e-3)


def test_explain_rejects_invalid_input():
    assert client.post("/explain", json={**PAYLOAD, "hour_of_day": 99}).status_code == 422


# ---- performance target (<300 ms) ----
def test_predict_latency_under_300ms():
    client.post("/predict", json=PAYLOAD)  # warm-up
    t = time.perf_counter()
    for _ in range(20):
        client.post("/predict", json=PAYLOAD)
    assert (time.perf_counter() - t) / 20 < 0.3


# ---- drift monitoring ----
def _frame(n, shift=0.0, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({
        "distance_km": r.normal(400 + shift, 100, n), "hour_of_day": r.integers(0, 24, n),
        "day_of_week": r.integers(0, 7, n), "processing_time_mins": r.normal(50, 10, n),
        "hub_encoded": r.integers(0, 12, n), "route_encoded": r.integers(0, 100, n),
    })


def test_no_drift_on_same_distribution(tmp_path):
    ref = build_reference(_frame(5000), str(tmp_path / "ref.json"))
    report = check_drift(_frame(2000, seed=5), ref)
    assert (report.status == "ok").all()


def test_drift_detected_when_distance_shifts(tmp_path):
    ref = build_reference(_frame(5000), str(tmp_path / "ref.json"))
    report = check_drift(_frame(2000, shift=250, seed=5), ref)
    assert report.set_index("feature").loc["distance_km", "status"] == "ALERT"
