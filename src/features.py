"""Feature engineering module for OTP prediction."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    RANDOM_SEED,
    TARGET,
    TEST_SIZE,
    VAL_SIZE,
)


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived temporal features."""
    df = df.copy()
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_winter"] = df["month"].isin([12, 1, 2, 3]).astype(int)
    df["is_peak_hour"] = ((df["scheduled_hour"] >= 7) & (df["scheduled_hour"] <= 9) |
                          (df["scheduled_hour"] >= 16) & (df["scheduled_hour"] <= 19)).astype(int)
    return df


def add_historical_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Add carrier/route historical delay rates using leave-one-out encoding."""
    df = df.copy()

    # Carrier delay rate (global average as fallback)
    global_rate = df[TARGET].mean()
    carrier_rates = df.groupby("carrier")[TARGET].transform("mean")
    df["carrier_historical_delay_rate"] = carrier_rates.fillna(global_rate).round(4)

    # Route delay rate
    df["route"] = df["origin"] + "-" + df["destination"]
    route_rates = df.groupby("route")[TARGET].transform("mean")
    df["route_historical_delay_rate"] = route_rates.fillna(global_rate).round(4)
    df = df.drop(columns=["route"])

    return df


def add_congestion_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour-based congestion index (proxy for airport busyness)."""
    df = df.copy()
    hour_counts = df.groupby("scheduled_hour")["flight_id"].transform("count")
    max_count = hour_counts.max()
    df["hour_congestion_index"] = (hour_counts / max_count).round(4)
    return df


def encode_categoricals(df: pd.DataFrame, encoders: dict | None = None,
                        fit: bool = True) -> tuple[pd.DataFrame, dict]:
    """Label-encode categorical features."""
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # Handle unseen labels
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
            df[col] = le.transform(df[col])

    return df, encoders


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select model features and target from the full dataframe."""
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].copy()
    y = df[TARGET].copy()
    return X, y


def prepare_splits(df: pd.DataFrame) -> dict:
    """Full feature engineering + train/val/test split pipeline.

    Returns a dict with X_train, X_val, X_test, y_train, y_val, y_test,
    encoders, and feature_names.
    """
    df = add_temporal_features(df)
    df = add_historical_rates(df)
    df = add_congestion_index(df)
    df, encoders = encode_categoricals(df, fit=True)

    X, y = build_feature_matrix(df)

    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    # Second split: train vs val
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, random_state=RANDOM_SEED, stratify=y_temp
    )

    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    print(f"Delay rate - Train: {y_train.mean():.1%} | Val: {y_val.mean():.1%} | Test: {y_test.mean():.1%}")

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "encoders": encoders,
        "feature_names": list(X.columns),
    }


def prepare_inference_features(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply feature engineering to inference data (no target)."""
    # Need a dummy target for historical rate calculation
    df = df.copy()
    if TARGET not in df.columns:
        df[TARGET] = 0  # placeholder

    df = add_temporal_features(df)
    df = add_historical_rates(df)
    df = add_congestion_index(df)
    df, _ = encode_categoricals(df, encoders=encoders, fit=False)

    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    available = [c for c in feature_cols if c in df.columns]
    return df[available]
