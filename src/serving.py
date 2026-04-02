"""FastAPI inference endpoint for OTP prediction."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import prepare_inference_features
from src.utils import load_model_artifact

logger = logging.getLogger("otp-serving")

_artifact: dict | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global _artifact
    try:
        _artifact = load_model_artifact("champion")
        logger.info("Model loaded successfully")
    except FileNotFoundError:
        logger.error("No champion model found. Run the training pipeline first.")
    yield
    _artifact = None


app = FastAPI(
    title="OTP Prediction API",
    description="Predicts whether a flight at YYZ will be delayed (>15 min).",
    version="1.0.0",
    lifespan=lifespan,
)


class FlightRequest(BaseModel):
    """Single flight prediction request."""
    flight_id: str = Field(..., example="FL000001")
    carrier: str = Field(..., example="AC")
    origin: str = Field(..., example="YYZ")
    destination: str = Field(..., example="YUL")
    aircraft_type: str = Field(..., example="A320")
    scheduled_hour: int = Field(..., ge=0, le=23, example=14)
    scheduled_minute: int = Field(0, ge=0, le=59, example=30)
    day_of_week: int = Field(..., ge=0, le=6, example=2)
    month: int = Field(..., ge=1, le=12, example=7)
    temperature_c: float = Field(..., example=22.5)
    wind_speed_kph: float = Field(..., ge=0, example=15.0)
    visibility_km: float = Field(..., ge=0, example=12.0)
    precipitation_mm: float = Field(..., ge=0, example=0.5)
    weather_condition: str = Field(..., example="Clear")
    dest_temperature_c: float = Field(..., example=20.0)
    dest_wind_speed_kph: float = Field(..., ge=0, example=10.0)
    dest_visibility_km: float = Field(..., ge=0, example=15.0)
    dest_precipitation_mm: float = Field(..., ge=0, example=0.0)
    dest_weather_condition: str = Field("Clear", example="Cloudy")
    flight_date: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))


class PredictionResponse(BaseModel):
    """Prediction result."""
    flight_id: str
    delay_probability: float
    is_delayed: bool
    confidence: float
    model_version: str = "champion"
    timestamp: str


class BatchRequest(BaseModel):
    """Batch prediction request."""
    flights: list[FlightRequest]


class BatchResponse(BaseModel):
    """Batch prediction result."""
    predictions: list[PredictionResponse]
    count: int


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy" if _artifact is not None else "model_not_loaded",
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(flight: FlightRequest):
    """Predict delay probability for a single flight."""
    if _artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([flight.model_dump()])
    df["flight_date"] = pd.to_datetime(df["flight_date"])

    X = prepare_inference_features(df, _artifact["encoders"])
    prob = float(_artifact["model"].predict_proba(X)[:, 1][0])
    is_delayed = prob >= 0.5

    return PredictionResponse(
        flight_id=flight.flight_id,
        delay_probability=round(prob, 4),
        is_delayed=is_delayed,
        confidence=round(abs(prob - 0.5) * 2, 4),
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    """Predict delay probability for a batch of flights."""
    if _artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([f.model_dump() for f in request.flights])
    df["flight_date"] = pd.to_datetime(df["flight_date"])

    X = prepare_inference_features(df, _artifact["encoders"])
    probs = _artifact["model"].predict_proba(X)[:, 1]

    predictions = []
    for i, flight in enumerate(request.flights):
        prob = float(probs[i])
        predictions.append(PredictionResponse(
            flight_id=flight.flight_id,
            delay_probability=round(prob, 4),
            is_delayed=prob >= 0.5,
            confidence=round(abs(prob - 0.5) * 2, 4),
            timestamp=datetime.now().isoformat(),
        ))

    return BatchResponse(predictions=predictions, count=len(predictions))


def start_server():
    """Start the API server."""
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    start_server()
