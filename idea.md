# End-to-End MLOps Pipeline for On-Time Performance Prediction

## Overview

Build the most production-ready project in the portfolio: a complete MLOps pipeline for predicting flight on-time performance (OTP) at YYZ. The pipeline covers data processing, model training, experiment tracking with MLflow, and a FastAPI inference endpoint with monitoring.

## Objective

Demonstrate senior-level ML engineering skills by building a fully operational prediction pipeline that could be deployed in a real production environment.

## Data

All data is **simulated**:

- **Flight records**: Synthetic historical flights with features (carrier, route, time of day, day of week, aircraft type) and OTP labels (on-time / delayed).
- **Weather data**: Simulated conditions at departure and arrival airports.
- **Training/serving split**: Generated data partitioned into training, validation, test, and ongoing inference batches to simulate a production data flow.

## Approach

1. Build a data ingestion and validation module that processes raw synthetic data into training-ready features.
2. Implement a training pipeline with hyperparameter tuning and cross-validation.
3. Track experiments, metrics, and model artifacts using MLflow.
4. Register the best model in MLflow Model Registry with versioning.
5. Build a FastAPI endpoint that serves predictions from the registered model.
6. Add basic monitoring: prediction distribution drift detection and performance logging.
7. Document the full pipeline with clear instructions for running each component.

## Impact

The capstone project of the portfolio, demonstrating end-to-end ML engineering capabilities ideal for senior data science and ML engineer interviews.
