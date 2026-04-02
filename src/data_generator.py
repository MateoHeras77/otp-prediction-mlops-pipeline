"""Synthetic data generator for flight OTP prediction.

Generates realistic flight records with weather data for YYZ-centric operations.
The delay probability is driven by a latent logistic model so that downstream
ML models have learnable signal.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    AIRCRAFT_TYPES,
    AIRPORTS,
    CARRIERS,
    DELAY_THRESHOLD_MINUTES,
    INFERENCE_DATA_DIR,
    N_HISTORICAL_FLIGHTS,
    N_INFERENCE_FLIGHTS,
    PRIMARY_AIRPORT,
    RANDOM_SEED,
    RAW_DATA_DIR,
    WEATHER_CONDITIONS,
)


def _generate_weather(rng: np.random.Generator, n: int, prefix: str = "") -> dict:
    """Generate weather features for a batch of flights."""
    condition_probs = [0.30, 0.25, 0.20, 0.10, 0.08, 0.07]
    conditions = rng.choice(WEATHER_CONDITIONS, size=n, p=condition_probs)

    temp_base = rng.normal(5, 15, size=n)
    temp = np.clip(temp_base, -30, 40)

    wind = np.abs(rng.normal(15, 10, size=n))
    visibility = np.clip(rng.normal(15, 5, size=n), 0.1, 30)
    precip = np.clip(rng.exponential(1.5, size=n), 0, 50)

    # Reduce visibility/increase precip for bad weather
    bad_wx = np.isin(conditions, ["Rain", "Snow", "Fog", "Thunderstorm"])
    visibility[bad_wx] *= 0.4
    precip[bad_wx] *= 2.5

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}temperature_c": np.round(temp, 1),
        f"{p}wind_speed_kph": np.round(wind, 1),
        f"{p}visibility_km": np.round(visibility, 1),
        f"{p}precipitation_mm": np.round(precip, 1),
        f"{p}weather_condition": conditions,
    }


def _compute_delay_probability(df: pd.DataFrame) -> np.ndarray:
    """Compute delay probability via a latent logistic model with realistic coefficients."""
    logit = np.zeros(len(df))

    # Base delay rate ~18%
    logit += -1.5

    # Weather impact (origin)
    logit += 0.02 * df["wind_speed_kph"].values
    logit -= 0.08 * df["visibility_km"].values
    logit += 0.04 * df["precipitation_mm"].values

    # Weather impact (destination)
    logit += 0.015 * df["dest_wind_speed_kph"].values
    logit -= 0.06 * df["dest_visibility_km"].values
    logit += 0.03 * df["dest_precipitation_mm"].values

    # Time effects
    hour = df["scheduled_hour"].values
    logit += 0.05 * np.maximum(hour - 8, 0)  # delays accumulate through the day
    logit -= 0.3 * ((hour >= 6) & (hour <= 9)).astype(float)  # morning bank advantage

    # Winter effect
    month = df["month"].values
    logit += 0.4 * np.isin(month, [12, 1, 2]).astype(float)
    logit += 0.2 * np.isin(month, [11, 3]).astype(float)

    # Weekend slightly lower delays
    dow = df["day_of_week"].values
    logit -= 0.15 * np.isin(dow, [5, 6]).astype(float)

    # Carrier effects (some carriers more reliable)
    carrier_effect = {"AC": -0.1, "WS": 0.0, "DL": -0.15, "UA": 0.1, "AA": 0.05,
                      "TS": 0.15, "PD": 0.2, "F8": 0.25, "QK": 0.1, "NK": 0.3}
    logit += df["carrier"].map(carrier_effect).fillna(0).values

    # Aircraft type effects
    type_effect = {"Q400": 0.2, "CRJ9": 0.15, "E190": 0.05, "B737": -0.05,
                   "A320": -0.05, "B787": -0.1, "A330": -0.1, "B777": -0.15,
                   "A321": 0.0, "B767": 0.0}
    logit += df["aircraft_type"].map(type_effect).fillna(0).values

    prob = 1 / (1 + np.exp(-logit))
    return prob


def generate_flights(n: int, rng: np.random.Generator, year_range=(2023, 2025)) -> pd.DataFrame:
    """Generate synthetic flight records with weather and delay labels."""
    # Random dates
    start = pd.Timestamp(f"{year_range[0]}-01-01")
    end = pd.Timestamp(f"{year_range[1]}-12-31")
    days = (end - start).days
    dates = start + pd.to_timedelta(rng.integers(0, days, size=n), unit="D")

    hours = rng.choice(range(5, 24), size=n, p=_hour_distribution())
    minutes = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], size=n)

    # Route generation: ~60% depart from YYZ, ~30% arrive at YYZ, ~10% other
    route_type = rng.choice(["depart", "arrive", "other"], size=n, p=[0.6, 0.3, 0.1])
    origins = np.where(
        route_type == "depart",
        PRIMARY_AIRPORT,
        rng.choice([a for a in AIRPORTS if a != PRIMARY_AIRPORT], size=n),
    )
    destinations = np.where(
        route_type == "arrive",
        PRIMARY_AIRPORT,
        rng.choice([a for a in AIRPORTS if a != PRIMARY_AIRPORT], size=n),
    )
    # Prevent same origin and destination
    same_mask = origins == destinations
    destinations[same_mask] = PRIMARY_AIRPORT

    carriers = rng.choice(CARRIERS, size=n)
    aircraft = rng.choice(AIRCRAFT_TYPES, size=n)

    df = pd.DataFrame({
        "flight_date": dates,
        "scheduled_hour": hours,
        "scheduled_minute": minutes,
        "carrier": carriers,
        "origin": origins,
        "destination": destinations,
        "aircraft_type": aircraft,
        "day_of_week": dates.dayofweek,
        "month": dates.month,
    })

    # Origin weather
    origin_wx = _generate_weather(rng, n)
    for k, v in origin_wx.items():
        df[k] = v

    # Destination weather
    dest_wx = _generate_weather(rng, n, prefix="dest")
    for k, v in dest_wx.items():
        df[k] = v

    # Compute delay
    prob = _compute_delay_probability(df)
    df["delay_probability"] = np.round(prob, 4)
    df["is_delayed"] = (rng.random(n) < prob).astype(int)

    # Simulated delay minutes (for delayed flights)
    df["delay_minutes"] = 0
    delayed_mask = df["is_delayed"] == 1
    n_delayed = delayed_mask.sum()
    df.loc[delayed_mask, "delay_minutes"] = np.round(
        np.clip(
            rng.exponential(30, size=n_delayed) + DELAY_THRESHOLD_MINUTES,
            DELAY_THRESHOLD_MINUTES,
            300,
        ),
        0,
    ).astype(int)

    # Flight ID
    df.insert(0, "flight_id", [f"FL{i:06d}" for i in range(n)])

    return df


def _hour_distribution() -> list[float]:
    """Realistic departure hour distribution (5-23h)."""
    weights = [2, 8, 10, 9, 7, 6, 8, 9, 8, 6, 5, 4, 5, 6, 5, 4, 3, 2, 1]
    total = sum(weights)
    return [w / total for w in weights]


def generate_and_save(seed: int = RANDOM_SEED) -> dict[str, Path]:
    """Generate all datasets and save to parquet."""
    from pathlib import Path

    rng = np.random.default_rng(seed)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    INFERENCE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Historical data
    historical = generate_flights(N_HISTORICAL_FLIGHTS, rng, year_range=(2023, 2025))
    hist_path = RAW_DATA_DIR / "flights_historical.parquet"
    historical.to_parquet(hist_path, index=False)

    # Inference batch (no labels)
    inference = generate_flights(N_INFERENCE_FLIGHTS, rng, year_range=(2025, 2026))
    inf_path = INFERENCE_DATA_DIR / "flights_inference.parquet"
    inference.drop(columns=["is_delayed", "delay_minutes", "delay_probability"]).to_parquet(
        inf_path, index=False
    )

    paths = {"historical": hist_path, "inference": inf_path}
    print(f"Generated {len(historical):,} historical flights -> {hist_path}")
    print(f"Generated {len(inference):,} inference flights  -> {inf_path}")
    print(f"Historical delay rate: {historical['is_delayed'].mean():.1%}")
    return paths


if __name__ == "__main__":
    generate_and_save()
