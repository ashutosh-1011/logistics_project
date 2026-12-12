# Model Card: Logistics Late-Delivery Early Warning

## Model
LightGBM classifier (tuned with RandomizedSearchCV, 30 candidates, 3-fold CV). Output: probability that a shipment is delivered late.

## Intended use
Early-warning tool for hub staff of a cold-chain distributor (Delhi network). A flagged shipment prompts staff to notify the hub and customer or reroute before an SLA breach. It is decision support, not an automatic decision-maker.

## Inputs
`distance_km`, `hour_of_day`, `day_of_week`, `processing_time_mins`, `hub_encoded`, `route_encoded`.

## Data
80,000 training rows and 20,000 test rows. <!-- TODO: state source (synthetic/sample of the 1.5M-row brief), time range, and how time zones, out-of-order scans and renamed hubs were cleaned. -->

## Performance (test set)
| Metric | Value |
|---|---|
| ROC-AUC | 0.660 |
| Recall (late) at threshold | 0.865 |
| Precision (late) at threshold | 0.270 |
| Decision threshold | 0.39 |

Baseline: <!-- TODO: fill in the baseline model and its metric from the notebook (e.g. logistic regression AUC) and the relative improvement. A constant/random predictor has AUC 0.50. -->

## Threshold choice (business justification)
A missed late shipment (false negative) costs about five times a false alarm (false positive): cost_FN = 5, cost_FP = 1. Minimizing expected cost therefore moves the threshold well below 0.50, to 0.39. Staff accept more false warnings (only about 27% of flags are truly late) in exchange for catching about 86% of late shipments. Against the default 0.50 threshold this saved 967 cost units on 20,000 test rows. The 5:1 ratio is an assumption to be confirmed with the business; if it changes, the threshold should be recomputed.

## Explainability
Global: SHAP summary plot in `training.ipynb`. Per shipment: `POST /explain` and the "Why this score?" chart in the UI (TreeSHAP values in log-odds).

## Limitations
- **Moderate discriminative power** (AUC 0.66): the model ranks risk better than chance but is far from perfect. Expect many false alarms.
- **Threshold selected on the test set.** The threshold was tuned on the same held-out set used to report recall and precision, so those figures are slightly optimistic. Recommended fix: choose the threshold on a time-based validation split and evaluate once on an untouched test set.
- Hub and route IDs are integer-encoded; new hubs or routes need re-encoding and retraining.
- Cost ratio is a business assumption, not measured.
- Performance may degrade as traffic patterns change; run `monitoring/drift.py` on incoming batches and retrain when alerts persist.

## Serving
FastAPI + Streamlit in one Docker image. Latency is about 1 ms per prediction.
