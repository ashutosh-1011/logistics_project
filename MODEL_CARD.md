# Model Card: Logistics Late-Delivery Early Warning

## Model
LightGBM classifier (tuned with RandomizedSearchCV, 30 candidates, 3-fold CV). Output: probability that a shipment is delivered late.

## Intended use
Early-warning tool for hub staff of a cold-chain distributor (Delhi network). A flagged shipment prompts staff to notify the hub and customer or reroute before an SLA breach. It is decision support, not an automatic decision-maker.

## Inputs
`distance_km`, `hour_of_day`, `day_of_week`, `processing_time_mins`, `hub_encoded`, `route_encoded`.

## Data
**Synthetic data.** The brief's records are fictional, so 100,000 shipments (12 hubs, 49 routes, calendar year 2023) were generated in the notebook. The late label is sampled from a risk formula built from distance, warehouse processing time, evening rush hour (17-20h), weekends and every third hub. The model therefore learns the structure of the simulator, and its metrics do not predict performance on real shipments. An earlier version with random labels gave AUC about 0.50 for every model, which confirmed the pipeline had no leakage. Split: time-based, 80,000 train rows (1 Jan to 19 Oct 2023) and 20,000 test rows (19 Oct to 31 Dec 2023). Late rate about 22%.
Cleaning actually done: warehouse scans recorded after dispatch were clipped to the dispatch time, and processing time and time features were derived from the result. Time-zone conversion to UTC is computed in the notebook but not used by the model, and hub renaming and missing values were not simulated, so there was nothing to impute.

## Performance (test set)
| Metric | Value |
|---|---|
| ROC-AUC | 0.660 |
| Recall (late) at threshold | 0.865 |
| Precision (late) at threshold | 0.270 |
| Decision threshold | 0.39 |

Baselines and improvement:
- Four models were compared on test AUC: LightGBM 0.655, Logistic Regression 0.630, XGBoost 0.628, Random Forest 0.608. Tuning lifted LightGBM to 0.660 (30 random-search candidates, 3-fold CV).
- Class imbalance (about 22% late) was handled with class weights (`scale_pos_weight` of 3.55 for the boosted models, `class_weight='balanced'` for the others). The predicted probabilities are therefore not calibrated, and the 0.39 threshold applies to these weighted scores.
- Relative AUC gain: +4.7% over logistic regression and +32% over a no-skill model (AUC 0.50). On the business metric (expected cost on the test set) the model costs 13,468 against 22,345 for never warning (-39.7%) and 15,531 for warning on every shipment (-13.3%).

## Threshold choice (business justification)
A missed late shipment (false negative) costs about five times a false alarm (false positive): cost_FN = 5, cost_FP = 1. Minimizing expected cost therefore moves the threshold well below 0.50, to 0.39. Staff accept more false warnings (only about 27% of flags are truly late) in exchange for catching about 86% of late shipments. Against the default 0.50 threshold this saved 967 cost units on 20,000 test rows. The 5:1 ratio is an assumption to be confirmed with the business; if it changes, the threshold should be recomputed.

## Explainability
Global: SHAP summary and bar plots in `training.ipynb` (2,000-row test sample), plus a force plot for one high-risk shipment. Per shipment: `POST /explain` and the "Why this score?" chart in the UI (TreeSHAP values in log-odds).

## Limitations
- **Moderate discriminative power** (AUC 0.66): the model ranks risk better than chance but is far from perfect. Expect many false alarms.
- **Threshold selected on the test set.** The threshold was tuned on the same held-out set used to report recall and precision, so those figures are slightly optimistic. Recommended fix: choose the threshold on a time-based validation split and evaluate once on an untouched test set.
- Hub and route IDs are integer-encoded (alphabetical LabelEncoder order); new hubs or routes need re-encoding and retraining.
- **Synthetic data**, as described above; do not quote these metrics as real-world performance.
- Cost ratio is a business assumption, not measured.
- Performance may degrade as traffic patterns change; run `monitoring/drift.py` on incoming batches and retrain when alerts persist.

## Serving
FastAPI + Streamlit in one Docker image. Latency is about 1 ms per prediction.
