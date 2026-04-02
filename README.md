# End-to-End MLOps Pipeline for On-Time Performance Prediction

A production-grade MLOps pipeline for predicting flight on-time performance (OTP) at Toronto Pearson International Airport (YYZ). Demonstrates senior-level ML engineering with experiment tracking, model serving, and drift monitoring.

## Architecture

```
┌──────────────┐    ┌──────────┐    ┌──────────────────┐    ┌──────────────┐
│  Synthetic    │───▶│   ETL    │───▶│    Feature        │───▶│   Model      │
│  Data Gen     │    │ Pipeline │    │   Engineering     │    │  Training    │
└──────────────┘    └──────────┘    └──────────────────┘    └──────┬───────┘
                                                                    │
                    ┌──────────┐    ┌──────────────────┐           │
                    │ Monitoring│◀───│   FastAPI         │◀──────────┘
                    │  & Drift  │    │  Serving API     │    MLflow Tracking
                    └──────────┘    └──────────────────┘    & Model Registry
```

## Key Features

- **Synthetic Data Generation**: Realistic flight records with weather data driven by a latent logistic model
- **ETL Pipeline**: Data validation, cleaning, and quality checks
- **Feature Engineering**: Temporal features, historical delay rates, congestion indices, categorical encoding
- **Multi-Model Training**: Logistic Regression baseline, LightGBM, and XGBoost with Optuna hyperparameter tuning
- **Experiment Tracking**: Full MLflow integration with parameter/metric logging and model registry
- **Model Serving**: FastAPI endpoint with single and batch prediction endpoints
- **Monitoring**: Statistical drift detection (KS-test, chi-squared) for features and predictions
- **Professional Notebooks**: 4 detailed Jupyter notebooks with Plotly visualizations, SHAP analysis, and business insights

## Project Structure

```
otp-prediction-mlops-pipeline/
├── pyproject.toml              # Project config & dependencies
├── README.md
├── src/
│   ├── config.py               # Centralized configuration
│   ├── data_generator.py       # Synthetic flight data generation
│   ├── etl.py                  # Data ingestion & validation
│   ├── features.py             # Feature engineering pipeline
│   ├── models.py               # Model training & MLflow logging
│   ├── pipeline.py             # End-to-end orchestration
│   ├── serving.py              # FastAPI inference endpoint
│   ├── monitoring.py           # Drift detection & logging
│   └── utils.py                # Shared utilities
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
├── tests/
│   └── test_pipeline.py
├── data/
│   ├── raw/                    # Generated raw data
│   ├── processed/              # Validated & cleaned data
│   └── inference/              # Inference batches
├── models/                     # Saved model artifacts
└── mlruns/                     # MLflow tracking data
```

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### Setup

```bash
# Install dependencies
uv sync

# Run the full training pipeline
uv run python -m src.pipeline

# Run with hyperparameter tuning (slower)
uv run python -c "from src.pipeline import run_training_pipeline; run_training_pipeline(tune=True)"
```

### Run Individual Components

```bash
# Generate synthetic data only
uv run python -m src.data_generator

# Run ETL pipeline
uv run python -m src.etl

# Start the prediction API
uv run python -m src.serving
```

### Run Tests

```bash
uv run pytest tests/ -v
```

### Launch Notebooks

```bash
uv run jupyter notebook notebooks/
```

### MLflow UI

```bash
uv run mlflow ui --backend-store-uri file://$(pwd)/mlruns
```

Then navigate to http://localhost:5000.

## API Endpoints

Once the training pipeline has run and a champion model is saved:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check and model status |
| `/predict` | POST | Single flight delay prediction |
| `/predict/batch` | POST | Batch flight delay predictions |
| `/docs` | GET | Interactive API documentation (Swagger UI) |

### Example Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "flight_id": "FL000001",
    "carrier": "AC",
    "origin": "YYZ",
    "destination": "YUL",
    "aircraft_type": "A320",
    "scheduled_hour": 14,
    "day_of_week": 2,
    "month": 7,
    "temperature_c": 22.5,
    "wind_speed_kph": 15.0,
    "visibility_km": 12.0,
    "precipitation_mm": 0.5,
    "weather_condition": "Clear",
    "dest_temperature_c": 20.0,
    "dest_wind_speed_kph": 10.0,
    "dest_visibility_km": 15.0,
    "dest_precipitation_mm": 0.0
  }'
```

## Models

| Model | Role | Description |
|-------|------|-------------|
| Logistic Regression | Baseline | Interpretable linear baseline with balanced class weights |
| LightGBM | Primary | Gradient boosted trees with Optuna-tuned hyperparameters |
| XGBoost | Challenger | Alternative GBDT for ensemble comparison |

## Data Schema

All data is **simulated** with realistic patterns:

- **50,000** historical flight records (2023-2025)
- **10 carriers**, **16 airports**, **10 aircraft types**
- Weather features at origin and destination
- Delay labels driven by a latent logistic model with carrier, weather, temporal, and aircraft effects

## Tech Stack

- **ML**: scikit-learn, LightGBM, XGBoost, Optuna, SHAP
- **Experiment Tracking**: MLflow
- **Serving**: FastAPI, Uvicorn, Pydantic
- **Monitoring**: SciPy (statistical tests), Evidently
- **Visualization**: Plotly
- **Data**: Pandas, PyArrow
- **Package Management**: uv
