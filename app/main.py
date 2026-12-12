from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_PATH    = os.path.join(MODEL_DIR, "logistics_model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "model_features.pkl")
META_PATH     = os.path.join(MODEL_DIR, "model_metadata.json")

model    = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

with open(META_PATH) as f:
    metadata = json.load(f)

THRESHOLD = round(float(metadata["decision_threshold"]), 2)

app = FastAPI(
    title="Logistics Late Delivery API",
    description="Predicts the probability that a shipment will arrive late.",
    version="1.0.0",
)

class ShipmentFeatures(BaseModel):
    distance_km:           float = Field(..., ge=0,   le=2000)
    hour_of_day:           int   = Field(..., ge=0,   le=23)
    day_of_week:           int   = Field(..., ge=0,   le=6)
    processing_time_mins:  float = Field(..., ge=0,   le=600)
    hub_encoded:           int   = Field(..., ge=0, le=11)
    route_encoded:         int   = Field(..., ge=0, le=48)

class PredictionResponse(BaseModel):
    late_probability: float
    threshold: float
    prediction: str
    action: str

class ContributionResponse(BaseModel):
    late_probability: float
    base_value_logodds: float
    contributions: dict  # feature -> SHAP value in log-odds (positive pushes toward "Late")


@app.get("/")
def root():
    return {
        "service": "Logistics Late Delivery API",
        "model": metadata["model_name"],
        "test_auc": metadata["test_auc"],
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metadata")
def get_metadata():
    return metadata

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: ShipmentFeatures):
    try:
        row = pd.DataFrame([payload.model_dump()])[features]
        prob = float(model.predict_proba(row)[0, 1])
        is_late = prob >= THRESHOLD

        return PredictionResponse(
            late_probability=round(prob, 4),
            threshold=THRESHOLD,
            prediction="Late" if is_late else "On time",
            action=(
                "Flag for early warning; notify hub and customer"
                if is_late else "Standard processing"
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/explain", response_model=ContributionResponse)
def explain(payload: ShipmentFeatures):
    """Per-shipment SHAP values (TreeSHAP via LightGBM's native pred_contrib).

    Values are in log-odds space: positive pushes toward 'Late', negative toward 'On time'.
    """
    try:
        row = pd.DataFrame([payload.model_dump()])[features]
        prob = float(model.predict_proba(row)[0, 1])
        contribs = model.predict(row, pred_contrib=True)[0]
        return ContributionResponse(
            late_probability=round(prob, 4),
            base_value_logodds=round(float(contribs[-1]), 4),
            contributions={f: round(float(v), 4) for f, v in zip(features, contribs[:-1])},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
