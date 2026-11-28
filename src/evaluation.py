"""Train a baseline regressor and evaluate it on the chronological holdout."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import mlflow
import mlflow.sklearn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "hist_gradient_boosting.joblib"
PREDICTION_PATH = ROOT / "predictions" / "validation_predictions.parquet"
METRICS_PATH = ROOT / "reports" / "evaluation_metrics.json"
REPORT_PATH = ROOT / "reports" / "evaluation_report.md"
TEST_PREDICTION_PATH = ROOT / "predictions" / "test_predictions.csv"
TARGET = "Sales"
IDENTIFIERS = ["Store", "Date"]


def rmspe(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Rossmann-style RMSPE, excluding zero-sales rows where division is undefined."""
    mask = actual != 0
    return float(np.sqrt(np.mean(np.square((actual[mask] - predicted[mask]) / actual[mask]))))


def run_evaluation() -> dict:
    train = pd.read_parquet(DATA / "train_split_processed.parquet")
    valid = pd.read_parquet(DATA / "val_split_processed.parquet")
    full_train = pd.read_parquet(DATA / "train_processed.parquet")
    test = pd.read_parquet(DATA / "test_processed.parquet")
    features = [c for c in train.columns if c not in {*IDENTIFIERS, TARGET}]
    if features != [c for c in valid.columns if c not in {*IDENTIFIERS, TARGET}]:
        raise ValueError("Training and validation feature schemas do not match")
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.08, max_iter=120,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=42,
    )
    model.fit(train[features], train[TARGET])
    predicted = np.maximum(model.predict(valid[features]), 0)
    actual = valid[TARGET].to_numpy(dtype=float)
    metrics = {
        "model": "HistGradientBoostingRegressor",
        "validation_start": str(valid.Date.min().date()),
        "validation_end": str(valid.Date.max().date()),
        "training_rows": int(len(train)), "validation_rows": int(len(valid)),
        "features": int(len(features)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "rmspe_nonzero_sales": rmspe(actual, predicted),
        "r2": float(r2_score(actual, predicted)),
        "zero_sales_rows_excluded_from_rmspe": int(np.count_nonzero(actual == 0)),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, MODEL_PATH)
    output = valid[IDENTIFIERS + [TARGET]].copy()
    output["PredictedSales"] = predicted
    output.to_parquet(PREDICTION_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(
        "# Validation Evaluation\n\n"
        "A HistGradientBoostingRegressor was fitted on the chronological training partition "
        "and evaluated on the held-out period. Predictions are clipped at zero. RMSPE excludes "
        "rows with zero actual sales because percentage error is undefined for those rows.\n\n"
        + "| Metric | Value |\n|---|---:|\n"
        + "\n".join(f"| {key} | {value:.4f} |" for key, value in metrics.items() if isinstance(value, float))
        + f"\n\nValidation period: {metrics['validation_start']} to {metrics['validation_end']} "
        f"({metrics['validation_rows']:,} rows).\n",
        encoding="utf-8",
    )
    # Track the holdout run locally so teammates can compare later experiments.
    mlflow_db = (ROOT / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    mlflow.set_experiment("rossmann-sales-forecasting")
    with mlflow.start_run(run_name="hist-gradient-boosting-validation"):
        mlflow.log_params({
            "model": "HistGradientBoostingRegressor",
            "learning_rate": 0.08, "max_iter": 120,
            "max_leaf_nodes": 31, "l2_regularization": 1.0,
            "random_state": 42, "feature_count": len(features),
            "validation_start": metrics["validation_start"],
            "validation_end": metrics["validation_end"],
        })
        mlflow.log_metrics({key: value for key, value in metrics.items() if isinstance(value, float)})
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.log_artifact(str(METRICS_PATH), artifact_path="reports")
        mlflow.log_artifact(str(REPORT_PATH), artifact_path="reports")
        mlflow.log_artifact(str(PREDICTION_PATH), artifact_path="predictions")

    # Refit on all labeled rows only after holdout evaluation, then forecast test.
    final_model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.08, max_iter=120,
        max_leaf_nodes=31, l2_regularization=1.0, random_state=42,
    )
    final_model.fit(full_train[features], full_train[TARGET])
    joblib.dump({"model": final_model, "features": features}, MODEL_PATH)
    test_predictions = np.maximum(final_model.predict(test[features]), 0)
    # Kaggle-compatible submission schema, preserving the original test Id order.
    test_output = test[["Id"]].copy()
    test_output["Sales"] = test_predictions
    test_output.to_csv(TEST_PREDICTION_PATH, index=False)
    print(json.dumps(metrics, indent=2))
    print(f"Saved final model: {MODEL_PATH}\nSaved validation predictions: {PREDICTION_PATH}"
          f"\nSaved test predictions: {TEST_PREDICTION_PATH}\nSaved report: {REPORT_PATH}"
          f"\nMLflow tracking database: {ROOT / 'mlflow.db'}")
    return metrics


if __name__ == "__main__":
    run_evaluation()
