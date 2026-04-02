"""Utility functions for the OTP prediction pipeline."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR


def save_model_artifact(model, encoders: dict, feature_names: list[str],
                        name: str = "champion") -> Path:
    """Save model + encoders + feature names as a single artifact."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "encoders": encoders,
        "feature_names": feature_names,
    }
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(artifact, path)
    print(f"Model artifact saved -> {path}")
    return path


def load_model_artifact(name: str = "champion") -> dict:
    """Load a saved model artifact."""
    path = MODELS_DIR / f"{name}.joblib"
    artifact = joblib.load(path)
    print(f"Model artifact loaded <- {path}")
    return artifact


def print_classification_report(y_true, y_pred, title: str = "Classification Report"):
    """Pretty-print a classification report."""
    from sklearn.metrics import classification_report
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, target_names=["On-Time", "Delayed"]))


def format_metrics_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """Format model comparison metrics into a table."""
    df = pd.DataFrame(metrics).T
    df.index.name = "Model"
    return df.round(4)
