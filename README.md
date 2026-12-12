# Logistics Early Warning System

A machine-learning-powered application designed to predict potential delivery delays and help logistics teams identify high-risk shipments before they become operational problems.

The system combines a FastAPI backend with an interactive Streamlit dashboard to assess shipment risk, estimate late-delivery probability, and recommend appropriate actions.

## Live Demo

Try the deployed application:

**[Launch Logistics Early Warning System](https://logisticsproject.streamlit.app/)**

The dashboard allows users to assess shipment risk and review delivery-delay predictions.

---

## Overview

Delivery delays can affect customer satisfaction, operational efficiency, and business costs.

The Logistics Early Warning System uses shipment-related information to estimate the probability of a late delivery. Based on a configurable risk threshold, it classifies shipments and recommends whether they should be flagged for review.

### Objectives

- Predict the probability of shipment delays.
- Identify high-risk deliveries in advance.
- Provide actionable recommendations.
- Explain prediction results through feature contributions.
- Offer an interactive dashboard for shipment risk assessment.

---

## Features

- **Delivery Risk Prediction:** Estimate the probability of a shipment arriving late.
- **Risk Classification:** Classify deliveries using a configurable probability threshold.
- **Explainable Predictions:** Understand factors contributing to a prediction.
- **Interactive Dashboard:** Assess shipment risk through a Streamlit interface.
- **REST API:** Access prediction functionality through FastAPI endpoints.
- **Health Monitoring:** Check API availability through a health endpoint.
- **Shipment Metadata:** Retrieve metadata required by the dashboard.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | Backend REST API |
| Streamlit | Interactive dashboard |
| LightGBM | Machine learning model |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Uvicorn | ASGI server |
| Joblib | Model serialization |

---

## Project Structure

```text
logistics_project/
├── .streamlit/
│   └── config.toml
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── streamlit_app.py
│   └── model/
│       ├── logistics_model.pkl
│       ├── model_features.pkl
│       └── model_metadata.json
├── docs/
│   └── architecture.md
├── monitoring/
│   └── drift.py
├── tests/
│   ├── test_api.py
│   └── test_model_and_drift.py
├── Dockerfile
├── MODEL_CARD.md
├── requirements.txt
├── start.sh
├── training.ipynb
└── README.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ashutosh-1011/logistics_project.git
cd logistics_project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Application Locally

The application consists of two components: the FastAPI backend and the Streamlit dashboard.

### Step 1: Start the FastAPI Backend

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Step 2: Start the Streamlit Dashboard

Open another terminal, activate the virtual environment, and execute:

```bash
python -m streamlit run app/streamlit_app.py
```

The dashboard will normally be available at:

`http://localhost:8501`

Keep the backend running while using the dashboard.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome endpoint |
| GET | `/health` | Check API health |
| GET | `/metadata` | Retrieve application metadata |
| POST | `/predict` | Predict shipment delivery risk |
| POST | `/explain` | Explain prediction contributions |

### Example Prediction Input

```json
{
  "distance_km": 450,
  "hour_of_day": 19,
  "day_of_week": 3,
  "processing_time_mins": 50,
  "hub_encoded": 3,
  "route_encoded": 41
}
```

### Example Prediction Output

```json
{
  "late_probability": 0.8017,
  "threshold": 0.39,
  "prediction": "Late",
  "action": "Flag for review"
}
```

The example illustrates a successful test case. Actual predictions depend on the input data and trained model.

---

## How It Works

1. **Shipment Data Input:** Shipment-related information is entered through the dashboard or API.
2. **Data Processing:** Input features are prepared for the trained machine-learning model.
3. **Risk Prediction:** The model estimates the probability of a late delivery.
4. **Threshold Comparison:** The probability is compared against the configured threshold.
5. **Risk Classification:** The shipment is classified based on its predicted risk.
6. **Action Recommendation:** High-risk shipments are flagged for further review.
7. **Prediction Explanation:** The explanation endpoint provides information about contributing factors.

---

## Testing

The project includes automated tests for API behavior, model predictions, and drift-monitoring functionality.

Run the test suite from the repository root:

```bash
pytest
```

---

## Deployment

- **Live application:** https://logisticsproject.streamlit.app/
- **Source code:** https://github.com/ashutosh-1011/logistics_project

---

## Future Improvements

- Real-time shipment tracking integration.
- Automated delivery delay notifications.
- Historical shipment analytics.
- Interactive route-risk visualization.
- Model performance monitoring.
- Continuous integration and deployment.
- Advanced explainability using SHAP.

---

## Disclaimer

This project is intended as a decision-support tool for identifying potential delivery delays. Predictions are estimates and should not be treated as guaranteed delivery outcomes.

---

## Author

GitHub: [ashutosh-1011](https://github.com/ashutosh-1011)
