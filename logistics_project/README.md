# Logistics Early Warning System

A production-style machine learning service that predicts the probability that a
cold-chain shipment will be delivered late, so hub staff can act before an SLA
breach.

Built as the capstone project for the Yuva Internship, following the
"Logistics ML Model with API" brief.

## What this project contains

| Deliverable | Location |
|---|---|
| Training notebook | `training.ipynb` |
| Trained model artifact | `app/model/logistics_model.pkl` |
| Decision threshold + metadata | `app/model/model_metadata.json` |
| FastAPI inference service | `app/main.py` |
| Streamlit staff-facing UI | `app/streamlit_app.py` |
| Pytest suite (22 tests: API, model contract, SHAP, latency, drift) | `tests/` |
| Drift monitoring (stretch) | `monitoring/drift.py` |
| Dockerfile + startup script | `Dockerfile`, `start.sh` |
| Model card | `MODEL_CARD.md` |
| Architecture notes | `docs/architecture.md` |

## Results at a glance

- **Model:** LightGBM (tuned with RandomizedSearchCV, 30 candidates, 3-fold CV)
- **Test AUC:** 0.6600
- **Decision threshold:** 0.39 (chosen to minimize expected business cost, not accuracy)
- **Recall on late shipments:** 0.865
- **Precision on late shipments:** 0.270
- **Cost saving vs default 0.50 threshold:** 967 cost units on 20,000 test rows

The threshold is intentionally low because the business cost matrix penalizes a
missed late shipment (False Negative) 5x more than a false warning (False Positive).
See `MODEL_CARD.md` for the full justification.

## Repository layout

```
logistics_project/
├── app/
│   ├── main.py              FastAPI service (/predict, /explain, /metadata, /health)
│   ├── streamlit_app.py     Streamlit UI with SHAP driver chart
│   ├── model/
│   │   ├── logistics_model.pkl
│   │   ├── model_features.pkl
│   │   └── model_metadata.json
│   └── __init__.py
├── monitoring/
│   └── drift.py             PSI + KS drift check, logs warnings
├── tests/
│   ├── test_api.py
│   ├── test_model_and_drift.py
│   └── __init__.py
├── docs/architecture.md
├── training.ipynb           Colab notebook
├── requirements.txt
├── Dockerfile
├── start.sh
├── .dockerignore
├── README.md
└── MODEL_CARD.md
```



## Run it (one command)

```bash
docker build -t logistics-ews . && docker run -p 8000:8000 -p 8501:8501 logistics-ews
```

- Streamlit UI: http://localhost:8501
- API docs (Swagger): http://localhost:8000/docs

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash start.sh                                          # API on :8000, UI on :8501
```

### Run the tests

```bash
pytest -q
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Late probability, decision at the cost-optimal threshold, recommended action |
| `POST /explain` | Per-shipment SHAP values (TreeSHAP, log-odds) for each feature |
| `GET /metadata` | Model name, threshold, cost matrix, test metrics |
| `GET /health` | Liveness probe |

Example:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"distance_km":450,"hour_of_day":19,"day_of_week":3,"processing_time_mins":50,"hub_encoded":3,"route_encoded":41}'
```

Measured latency is about 1 ms per prediction locally (target: under 300 ms); this is asserted in the test suite.

## Drift monitoring

```bash
python -m monitoring.drift build-reference training_data.csv   # once
python -m monitoring.drift check new_batch.csv                 # exit code 1 and a log line if drift
```

PSI above 0.10 logs a warning and above 0.25 an alert, per feature, to `logs/drift.log`.
