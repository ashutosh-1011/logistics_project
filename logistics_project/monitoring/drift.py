"""Drift monitoring: compare new data against the training distribution.

Usage:
    # 1) one-off: build reference stats from the training data
    python -m monitoring.drift build-reference train.csv
    # 2) any time: check a batch of new shipments
    python -m monitoring.drift check new_batch.csv

Metrics: Population Stability Index (PSI) and two-sample KS test per feature.
PSI < 0.1 stable | 0.1-0.25 moderate shift (warning) | > 0.25 major shift (alert).
Warnings are written to logs/drift.log and printed to stdout.
"""
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

FEATURES = ["distance_km", "hour_of_day", "day_of_week",
            "processing_time_mins", "hub_encoded", "route_encoded"]
REF_PATH = os.path.join(os.path.dirname(__file__), "reference_stats.json")
LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs", "drift.log")
PSI_WARN, PSI_ALERT, N_BINS = 0.10, 0.25, 10

os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
logger = logging.getLogger("drift")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler(LOG_PATH))
    logger.addHandler(logging.StreamHandler(sys.stdout))


def psi(expected_frac, actual_frac, eps=1e-6):
    e = np.clip(np.asarray(expected_frac, float), eps, None)
    a = np.clip(np.asarray(actual_frac, float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(df: pd.DataFrame, path: str = REF_PATH) -> dict:
    ref = {}
    for col in FEATURES:
        x = df[col].dropna().to_numpy(float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        frac = np.histogram(x, bins=edges)[0] / len(x)
        ref[col] = {"edges": [None if np.isinf(e) else float(e) for e in edges],
                    "fractions": frac.tolist(),
                    "sample": np.random.default_rng(0).choice(x, min(5000, len(x)), replace=False).tolist()}
    with open(path, "w") as f:
        json.dump(ref, f)
    return ref


def check_drift(new_df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    from scipy.stats import ks_2samp
    rows = []
    for col in FEATURES:
        edges = np.array([-np.inf if e is None and i == 0 else (np.inf if e is None else e)
                          for i, e in enumerate(ref[col]["edges"])])
        x = new_df[col].dropna().to_numpy(float)
        frac = np.histogram(x, bins=edges)[0] / max(len(x), 1)
        score = psi(ref[col]["fractions"], frac)
        ks = ks_2samp(ref[col]["sample"], x)
        status = "ALERT" if score > PSI_ALERT else "WARNING" if score > PSI_WARN else "ok"
        rows.append({"feature": col, "psi": round(score, 4), "ks_stat": round(ks.statistic, 4),
                     "ks_pvalue": round(ks.pvalue, 4), "status": status})
        if status != "ok":
            logger.warning("DRIFT %s on '%s': PSI=%.3f, KS=%.3f", status, col, score, ks.statistic)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cmd, csv = sys.argv[1], sys.argv[2]
    data = pd.read_csv(csv)
    if cmd == "build-reference":
        build_reference(data)
        print(f"Reference saved to {REF_PATH}")
    elif cmd == "check":
        with open(REF_PATH) as f:
            report = check_drift(data, json.load(f))
        print(report.to_string(index=False))
        if (report.status != "ok").any():
            sys.exit(1)
