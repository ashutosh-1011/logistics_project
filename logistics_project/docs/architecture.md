# Architecture

```
Browser ──► Streamlit UI (:8501) ──HTTP/JSON──► FastAPI (:8000) ──► LightGBM model (joblib)
                                                    │
                                                    ├─ /predict  probability + threshold decision
                                                    ├─ /explain  TreeSHAP contributions
                                                    └─ /metadata model card data

New data batches ──► monitoring/drift.py (PSI + KS vs training reference) ──► logs/drift.log
```

- **Validation:** Pydantic enforces ranges (e.g. hour 0-23, distance 0-2000 km); bad input returns HTTP 422.
- **Model loading:** once at startup (`app/main.py`), so each request only runs inference.
- **Threshold:** read from `model_metadata.json`, so retraining updates behaviour without code changes.
- **Packaging:** one Docker image runs both processes via `start.sh`, with a `/health` healthcheck.
