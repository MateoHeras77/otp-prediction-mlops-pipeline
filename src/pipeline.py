"""Orchestration module: runs the full training pipeline end-to-end."""

import mlflow

from src.config import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI
from src.data_generator import generate_and_save
from src.etl import run_etl
from src.features import prepare_splits
from src.models import (
    cross_validate_model,
    log_experiment,
    train_baseline,
    train_lightgbm,
    train_xgboost,
    tune_lightgbm,
)
from src.utils import print_classification_report, save_model_artifact


def run_training_pipeline(tune: bool = False, optuna_trials: int = 30) -> dict:
    """Execute the full training pipeline.

    Steps:
        1. Generate synthetic data
        2. Run ETL
        3. Feature engineering + splits
        4. Train baseline + LightGBM + XGBoost
        5. (Optional) Tune LightGBM with Optuna
        6. Log all experiments to MLflow
        7. Save champion model artifact
    """
    print("\n" + "=" * 70)
    print("  OTP PREDICTION PIPELINE - TRAINING RUN")
    print("=" * 70)

    # Step 1: Data generation
    print("\n[1/7] Generating synthetic data...")
    generate_and_save()

    # Step 2: ETL
    print("\n[2/7] Running ETL pipeline...")
    df = run_etl()

    # Step 3: Feature engineering
    print("\n[3/7] Building features and splitting data...")
    splits = prepare_splits(df)

    X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
    y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]

    # Step 4: Train models
    print("\n[4/7] Training models...")

    results = {}

    # Baseline
    print("  -> Logistic Regression (baseline)...")
    results["baseline"] = train_baseline(X_train, y_train, X_val, y_val)

    # LightGBM
    print("  -> LightGBM...")
    lgbm_params = None
    if tune:
        print(f"  -> Tuning LightGBM ({optuna_trials} trials)...")
        lgbm_params = tune_lightgbm(X_train, y_train, X_val, y_val, n_trials=optuna_trials)
    results["lightgbm"] = train_lightgbm(X_train, y_train, X_val, y_val, params=lgbm_params)

    # XGBoost
    print("  -> XGBoost...")
    results["xgboost"] = train_xgboost(X_train, y_train, X_val, y_val)

    # Step 5: Cross-validation on best model
    print("\n[5/7] Cross-validating models...")
    cv_results = {}
    for key, res in results.items():
        cv = cross_validate_model(res["model"], X_train, y_train)
        cv_results[key] = cv
        print(f"  {res['name']}: CV ROC-AUC = {cv['cv_roc_auc_mean']:.4f} +/- {cv['cv_roc_auc_std']:.4f}")

    # Step 6: Log to MLflow
    print("\n[6/7] Logging experiments to MLflow...")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    run_ids = {}
    for key, res in results.items():
        run_ids[key] = log_experiment(res, cv_results.get(key), tags={"stage": "training"})

    # Step 7: Select champion and evaluate on test set
    print("\n[7/7] Selecting champion model and evaluating on test set...")
    champion_key = max(results, key=lambda k: results[k]["metrics"]["roc_auc"])
    champion = results[champion_key]
    print(f"  Champion: {champion['name']} (val ROC-AUC: {champion['metrics']['roc_auc']:.4f})")

    # Test set evaluation
    y_test_pred = champion["model"].predict(X_test)
    y_test_prob = champion["model"].predict_proba(X_test)[:, 1]
    print_classification_report(y_test, y_test_pred, title=f"Test Set - {champion['name']}")

    from src.models import get_metrics
    test_metrics = get_metrics(y_test, y_test_pred, y_test_prob)
    print(f"  Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"  Test F1:      {test_metrics['f1']:.4f}")

    # Save champion artifact
    save_model_artifact(champion["model"], splits["encoders"], splits["feature_names"])

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)

    return {
        "results": results,
        "cv_results": cv_results,
        "champion": champion_key,
        "test_metrics": test_metrics,
        "splits": splits,
        "run_ids": run_ids,
    }


if __name__ == "__main__":
    run_training_pipeline(tune=False)
