"""Centralized configuration for the OTP prediction pipeline."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INFERENCE_DATA_DIR = DATA_DIR / "inference"
MODELS_DIR = PROJECT_ROOT / "models"
MLFLOW_TRACKING_URI = f"file://{PROJECT_ROOT / 'mlruns'}"

# ── Data generation ────────────────────────────────────────────────────────────
RANDOM_SEED = 42
N_HISTORICAL_FLIGHTS = 50_000
N_INFERENCE_FLIGHTS = 1_000
DELAY_THRESHOLD_MINUTES = 15

CARRIERS = ["AC", "WS", "TS", "PD", "F8", "QK", "DL", "UA", "AA", "NK"]
AIRCRAFT_TYPES = ["B737", "B787", "A320", "A321", "CRJ9", "E190", "B777", "A330", "Q400", "B767"]
AIRPORTS = [
    "YYZ", "YVR", "YUL", "YOW", "YWG", "YEG", "YYC", "YHZ",
    "ORD", "JFK", "LAX", "ATL", "DFW", "MIA", "LHR", "FRA",
]
PRIMARY_AIRPORT = "YYZ"

WEATHER_CONDITIONS = ["Clear", "Cloudy", "Rain", "Snow", "Fog", "Thunderstorm"]

# ── Feature engineering ────────────────────────────────────────────────────────
CATEGORICAL_FEATURES = ["carrier", "origin", "destination", "aircraft_type", "weather_condition"]
NUMERICAL_FEATURES = [
    "scheduled_hour",
    "day_of_week",
    "month",
    "temperature_c",
    "wind_speed_kph",
    "visibility_km",
    "precipitation_mm",
    "dest_temperature_c",
    "dest_wind_speed_kph",
    "dest_visibility_km",
    "dest_precipitation_mm",
    "carrier_historical_delay_rate",
    "route_historical_delay_rate",
    "hour_congestion_index",
    "is_weekend",
    "is_winter",
    "is_peak_hour",
]
TARGET = "is_delayed"

# ── Model training ─────────────────────────────────────────────────────────────
TEST_SIZE = 0.2
VAL_SIZE = 0.15
CV_FOLDS = 5
OPTUNA_N_TRIALS = 50
MLFLOW_EXPERIMENT_NAME = "otp-prediction-yyz"

# ── Serving ────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
MODEL_ALIAS = "champion"

# ── Monitoring ─────────────────────────────────────────────────────────────────
DRIFT_SIGNIFICANCE_LEVEL = 0.05
PREDICTION_LOG_PATH = PROJECT_ROOT / "logs" / "predictions.log"
