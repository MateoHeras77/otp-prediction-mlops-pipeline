"""Model training, hyperparameter tuning, and evaluation."""

import json
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import CV_FOLDS, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI, OPTUNA_N_TRIALS, RANDOM_SEED


def get_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Compute a comprehensive set of classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "brier_score": brier_score_loss(y_true, y_prob),
    }


def train_baseline(X_train, y_train, X_val, y_val) -> dict[str, Any]:
    """Train a Logistic Regression baseline."""
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]
    metrics = get_metrics(y_val, y_pred, y_prob)

    return {"model": model, "name": "LogisticRegression", "metrics": metrics, "params": {}}


def train_lightgbm(X_train, y_train, X_val, y_val, params: dict | None = None) -> dict[str, Any]:
    """Train a LightGBM classifier."""
    import lightgbm as lgb

    default_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "verbosity": -1,
        "random_state": RANDOM_SEED,
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 31,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 20,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "is_unbalance": True,
    }
    if params:
        default_params.update(params)

    model = lgb.LGBMClassifier(**default_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]
    metrics = get_metrics(y_val, y_pred, y_prob)

    return {"model": model, "name": "LightGBM", "metrics": metrics, "params": default_params}


def train_xgboost(X_train, y_train, X_val, y_val, params: dict | None = None) -> dict[str, Any]:
    """Train an XGBoost classifier."""
    import xgboost as xgb

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    default_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": RANDOM_SEED,
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "verbosity": 0,
    }
    if params:
        default_params.update(params)

    model = xgb.XGBClassifier(**default_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]
    metrics = get_metrics(y_val, y_pred, y_prob)

    return {"model": model, "name": "XGBoost", "metrics": metrics, "params": default_params}


def tune_lightgbm(X_train, y_train, X_val, y_val, n_trials: int = OPTUNA_N_TRIALS) -> dict:
    """Hyperparameter optimization for LightGBM using Optuna."""
    import lightgbm as lgb

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = lgb.LGBMClassifier(
            objective="binary", metric="binary_logloss", verbosity=-1,
            random_state=RANDOM_SEED, is_unbalance=True, **params,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        y_prob = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, y_prob)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", study_name="lgbm-tuning")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"Best trial ROC-AUC: {study.best_value:.4f}")
    print(f"Best params: {json.dumps(study.best_params, indent=2)}")

    return study.best_params


def cross_validate_model(model, X, y, cv_folds: int = CV_FOLDS) -> dict[str, float]:
    """Run stratified k-fold cross-validation."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_SEED)

    scoring_metrics = ["roc_auc", "f1", "precision", "recall"]
    results = {}
    for metric in scoring_metrics:
        scores = cross_val_score(model, X, y, cv=skf, scoring=metric, n_jobs=-1)
        results[f"cv_{metric}_mean"] = scores.mean()
        results[f"cv_{metric}_std"] = scores.std()

    return results


def log_experiment(result: dict, cv_results: dict | None = None, tags: dict | None = None) -> str:
    """Log a model training run to MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=result["name"]) as run:
        # Log parameters
        safe_params = {k: str(v) if not isinstance(v, (int, float, bool)) else v
                       for k, v in result["params"].items()}
        mlflow.log_params(safe_params)

        # Log metrics
        mlflow.log_metrics(result["metrics"])
        if cv_results:
            mlflow.log_metrics(cv_results)

        # Log tags
        mlflow.set_tag("model_type", result["name"])
        if tags:
            for k, v in tags.items():
                mlflow.set_tag(k, v)

        # Log model
        mlflow.sklearn.log_model(
            result["model"],
            artifact_path="model",
            registered_model_name=f"otp-{result['name'].lower()}",
        )

        run_id = run.info.run_id
        print(f"MLflow run logged: {result['name']} | run_id={run_id}")
        print(f"  ROC-AUC: {result['metrics']['roc_auc']:.4f} | F1: {result['metrics']['f1']:.4f}")

    return run_id
