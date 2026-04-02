"""Unit tests for the OTP prediction pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.config import CARRIERS, AIRPORTS, AIRCRAFT_TYPES, TARGET
from src.data_generator import generate_flights
from src.etl import validate_data
from src.features import (
    add_congestion_index,
    add_historical_rates,
    add_temporal_features,
    encode_categoricals,
    prepare_splits,
)
from src.models import get_metrics, train_baseline
from src.monitoring import detect_feature_drift, detect_prediction_drift


@pytest.fixture
def sample_data():
    """Generate a small sample dataset for testing."""
    rng = np.random.default_rng(42)
    return generate_flights(1000, rng)


@pytest.fixture
def processed_data(sample_data):
    """Validated sample data."""
    return validate_data(sample_data)


class TestDataGenerator:
    def test_generates_correct_number_of_rows(self):
        rng = np.random.default_rng(0)
        df = generate_flights(500, rng)
        assert len(df) == 500

    def test_has_required_columns(self, sample_data):
        required = ["flight_id", "carrier", "origin", "destination",
                     "aircraft_type", "scheduled_hour", "month", "is_delayed"]
        for col in required:
            assert col in sample_data.columns

    def test_delay_rate_is_realistic(self, sample_data):
        rate = sample_data["is_delayed"].mean()
        assert 0.05 < rate < 0.60, f"Delay rate {rate:.2%} is outside realistic range"

    def test_carriers_are_valid(self, sample_data):
        assert set(sample_data["carrier"].unique()).issubset(set(CARRIERS))

    def test_airports_are_valid(self, sample_data):
        all_airports = set(sample_data["origin"].unique()) | set(sample_data["destination"].unique())
        assert all_airports.issubset(set(AIRPORTS))


class TestETL:
    def test_validate_removes_duplicates(self, sample_data):
        # Add a duplicate
        dup = pd.concat([sample_data, sample_data.iloc[:5]], ignore_index=True)
        result = validate_data(dup)
        assert len(result) == len(sample_data)

    def test_validate_handles_nulls(self, sample_data):
        sample_data.loc[0, "temperature_c"] = np.nan
        result = validate_data(sample_data)
        assert result["temperature_c"].isnull().sum() == 0


class TestFeatures:
    def test_temporal_features(self, processed_data):
        df = add_temporal_features(processed_data)
        assert "is_weekend" in df.columns
        assert "is_winter" in df.columns
        assert "is_peak_hour" in df.columns
        assert df["is_weekend"].isin([0, 1]).all()

    def test_historical_rates(self, processed_data):
        df = add_historical_rates(processed_data)
        assert "carrier_historical_delay_rate" in df.columns
        assert "route_historical_delay_rate" in df.columns
        assert df["carrier_historical_delay_rate"].between(0, 1).all()

    def test_congestion_index(self, processed_data):
        df = add_congestion_index(processed_data)
        assert "hour_congestion_index" in df.columns
        assert df["hour_congestion_index"].between(0, 1).all()

    def test_encode_categoricals(self, processed_data):
        df, encoders = encode_categoricals(processed_data)
        assert len(encoders) > 0
        assert df["carrier"].dtype in (np.int32, np.int64)

    def test_prepare_splits(self, processed_data):
        splits = prepare_splits(processed_data)
        assert "X_train" in splits
        assert "y_test" in splits
        total = len(splits["X_train"]) + len(splits["X_val"]) + len(splits["X_test"])
        assert total == len(processed_data)


class TestModels:
    def test_metrics_computation(self):
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 0])
        y_prob = np.array([0.1, 0.6, 0.8, 0.9, 0.3])
        metrics = get_metrics(y_true, y_pred, y_prob)
        assert "roc_auc" in metrics
        assert "f1" in metrics
        assert 0 <= metrics["roc_auc"] <= 1

    def test_baseline_training(self, processed_data):
        splits = prepare_splits(processed_data)
        result = train_baseline(splits["X_train"], splits["y_train"],
                                splits["X_val"], splits["y_val"])
        assert result["model"] is not None
        assert result["metrics"]["roc_auc"] > 0.5


class TestMonitoring:
    def test_feature_drift_no_drift(self):
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({"a": rng.normal(0, 1, 500), "b": rng.normal(0, 1, 500)})
        cur = pd.DataFrame({"a": rng.normal(0, 1, 500), "b": rng.normal(0, 1, 500)})
        result = detect_feature_drift(ref, cur)
        assert result["overall_drift"] is False

    def test_feature_drift_detects_drift(self):
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({"a": rng.normal(0, 1, 500)})
        cur = pd.DataFrame({"a": rng.normal(5, 1, 500)})  # big shift
        result = detect_feature_drift(ref, cur)
        assert result["overall_drift"] is True

    def test_prediction_drift(self):
        rng = np.random.default_rng(42)
        ref = rng.random(500)
        cur = rng.random(500) + 0.3  # shifted
        result = detect_prediction_drift(ref, cur)
        assert result["drifted"] is True
