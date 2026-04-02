"""Monitoring module: drift detection, prediction logging, and performance tracking."""

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DRIFT_SIGNIFICANCE_LEVEL, PREDICTION_LOG_PATH

logger = logging.getLogger("otp-monitoring")


def detect_feature_drift(reference: pd.DataFrame, current: pd.DataFrame,
                         significance: float = DRIFT_SIGNIFICANCE_LEVEL) -> dict:
    """Detect distribution drift between reference and current data using KS-test for
    numerical features and chi-squared test for categorical features.

    Returns a dict with per-feature drift results and an overall drift flag.
    """
    results = {}
    drifted_features = []

    for col in reference.columns:
        if col not in current.columns:
            continue

        if reference[col].dtype in ("float64", "int64", "int32", "float32"):
            stat, p_value = stats.ks_2samp(reference[col].dropna(), current[col].dropna())
            test = "ks_test"
        else:
            ref_counts = reference[col].value_counts()
            cur_counts = current[col].value_counts()
            all_cats = set(ref_counts.index) | set(cur_counts.index)
            ref_freq = np.array([ref_counts.get(c, 0) for c in all_cats], dtype=float)
            cur_freq = np.array([cur_counts.get(c, 0) for c in all_cats], dtype=float)
            # Normalize to same sample size
            cur_freq = cur_freq * (ref_freq.sum() / max(cur_freq.sum(), 1))
            cur_freq = np.maximum(cur_freq, 0.001)  # avoid zero expected
            stat, p_value = stats.chisquare(ref_freq, f_exp=cur_freq)
            test = "chi_squared"

        is_drifted = p_value < significance
        results[col] = {
            "test": test,
            "statistic": round(float(stat), 6),
            "p_value": round(float(p_value), 6),
            "drifted": is_drifted,
        }
        if is_drifted:
            drifted_features.append(col)

    overall_drift = len(drifted_features) > 0
    return {
        "timestamp": datetime.now().isoformat(),
        "n_features_tested": len(results),
        "n_features_drifted": len(drifted_features),
        "drifted_features": drifted_features,
        "overall_drift": overall_drift,
        "significance_level": significance,
        "details": results,
    }


def detect_prediction_drift(reference_probs: np.ndarray,
                            current_probs: np.ndarray,
                            significance: float = DRIFT_SIGNIFICANCE_LEVEL) -> dict:
    """Detect drift in model prediction distributions."""
    stat, p_value = stats.ks_2samp(reference_probs, current_probs)

    ref_rate = (reference_probs >= 0.5).mean()
    cur_rate = (current_probs >= 0.5).mean()

    return {
        "timestamp": datetime.now().isoformat(),
        "ks_statistic": round(float(stat), 6),
        "p_value": round(float(p_value), 6),
        "drifted": p_value < significance,
        "reference_delay_rate": round(float(ref_rate), 4),
        "current_delay_rate": round(float(cur_rate), 4),
        "rate_delta": round(float(cur_rate - ref_rate), 4),
        "reference_mean_prob": round(float(reference_probs.mean()), 4),
        "current_mean_prob": round(float(current_probs.mean()), 4),
    }


def log_prediction(flight_id: str, probability: float, is_delayed: bool,
                   features: dict | None = None) -> None:
    """Append a prediction record to the prediction log."""
    PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(),
        "flight_id": flight_id,
        "delay_probability": probability,
        "is_delayed": is_delayed,
    }
    if features:
        record["features"] = features

    with open(PREDICTION_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def generate_monitoring_report(reference: pd.DataFrame, current: pd.DataFrame,
                               reference_probs: np.ndarray,
                               current_probs: np.ndarray) -> dict:
    """Generate a comprehensive monitoring report."""
    feature_drift = detect_feature_drift(reference, current)
    prediction_drift = detect_prediction_drift(reference_probs, current_probs)

    report = {
        "report_timestamp": datetime.now().isoformat(),
        "data_summary": {
            "reference_samples": len(reference),
            "current_samples": len(current),
        },
        "feature_drift": feature_drift,
        "prediction_drift": prediction_drift,
        "alerts": [],
    }

    if feature_drift["overall_drift"]:
        report["alerts"].append({
            "level": "WARNING",
            "message": f"Feature drift detected in {feature_drift['n_features_drifted']} features: "
                       f"{feature_drift['drifted_features']}",
        })

    if prediction_drift["drifted"]:
        report["alerts"].append({
            "level": "CRITICAL",
            "message": f"Prediction distribution drift detected "
                       f"(KS stat={prediction_drift['ks_statistic']:.4f}, "
                       f"p={prediction_drift['p_value']:.4f})",
        })

    return report
