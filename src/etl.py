"""ETL module: data ingestion, validation, and cleaning."""

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, TARGET


def load_raw_data(path: str | None = None) -> pd.DataFrame:
    """Load raw flight data from parquet."""
    if path is None:
        path = RAW_DATA_DIR / "flights_historical.parquet"
    df = pd.read_parquet(path)
    print(f"Loaded {len(df):,} records from {path}")
    return df


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run data quality checks and return a validated dataframe."""
    initial_rows = len(df)
    issues = []

    # Check required columns
    required = ["flight_id", "carrier", "origin", "destination", TARGET]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Drop duplicates
    df = df.drop_duplicates(subset=["flight_id"])
    if (dropped := initial_rows - len(df)) > 0:
        issues.append(f"Dropped {dropped} duplicate flight_id rows")

    # Null checks
    null_counts = df.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if len(cols_with_nulls) > 0:
        for col, count in cols_with_nulls.items():
            issues.append(f"Column '{col}' has {count} nulls")
        # Fill numeric nulls with median, categorical with mode
        for col in cols_with_nulls.index:
            if df[col].dtype in ("float64", "int64"):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    # Range validation
    if "scheduled_hour" in df.columns:
        invalid_hours = (df["scheduled_hour"] < 0) | (df["scheduled_hour"] > 23)
        if invalid_hours.any():
            issues.append(f"Dropped {invalid_hours.sum()} rows with invalid hours")
            df = df[~invalid_hours]

    if "visibility_km" in df.columns:
        df["visibility_km"] = df["visibility_km"].clip(lower=0)
        df["dest_visibility_km"] = df["dest_visibility_km"].clip(lower=0)

    print(f"Validation complete: {initial_rows} -> {len(df)} rows")
    if issues:
        for issue in issues:
            print(f"  - {issue}")

    return df.reset_index(drop=True)


def save_processed(df: pd.DataFrame, filename: str = "flights_processed.parquet") -> None:
    """Save processed dataframe to parquet."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DATA_DIR / filename
    df.to_parquet(path, index=False)
    print(f"Saved processed data ({len(df):,} rows) -> {path}")


def run_etl() -> pd.DataFrame:
    """Execute the full ETL pipeline."""
    df = load_raw_data()
    df = validate_data(df)
    save_processed(df)
    return df


if __name__ == "__main__":
    run_etl()
