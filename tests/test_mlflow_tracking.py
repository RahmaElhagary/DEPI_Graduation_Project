import json
import tempfile
import unittest
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.mlflow_tracking import (
    DEFAULT_EXPERIMENT_NAME,
    log_rossmann_mlflow_experiment,
    resolve_tracking_uri,
)


class MLflowTrackingTests(unittest.TestCase):
    def test_resolve_tracking_uri_prefers_argument(self):
        self.assertEqual(resolve_tracking_uri("sqlite:///custom.db"), "sqlite:///custom.db")

    def test_end_to_end_tracking_is_idempotent_and_loadable(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "predictions").mkdir()
            (root / "reports").mkdir()
            (root / "data" / "processed").mkdir(parents=True)

            rng = np.random.default_rng(42)
            dates = pd.date_range("2015-06-14", periods=48, freq="D")
            rows = []
            for d in dates:
                for store in (1, 2):
                    rows.append({
                        "Store": store,
                        "Date": d,
                        "Open": 1,
                        "Promo": int(d.day_of_week in (0, 2)),
                        "sales_lag_49d": float(rng.uniform(4000, 8000)),
                        "Sales": float(rng.uniform(4000, 9000)),
                    })
            val_df = pd.DataFrame(rows)
            features = ["Open", "Promo", "sales_lag_49d"]
            val_df.to_parquet(root / "data" / "processed" / "val_split_processed.parquet", index=False)

            models = {
                "lightgbm": Ridge(alpha=1.0).fit(val_df[features], val_df["Sales"]),
                "xgboost": Ridge(alpha=2.0).fit(val_df[features], val_df["Sales"]),
                "random_forest": Ridge(alpha=3.0).fit(val_df[features], val_df["Sales"]),
                "hist_gradient_boosting": Ridge(alpha=4.0).fit(val_df[features], val_df["Sales"]),
                "ridge_regression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(val_df[features], val_df["Sales"]),
                "linear_regression": make_pipeline(StandardScaler(), LinearRegression()).fit(val_df[features], val_df["Sales"]),
                "dummy_baseline": DummyRegressor(strategy="mean").fit(val_df[features], val_df["Sales"]),
            }

            comp_rows = []
            cv_rows = []
            pred_df = val_df[["Store", "Date", "Sales"]].copy()
            for idx, (name, est) in enumerate(models.items(), 1):
                joblib.dump(
                    {
                        "model": est,
                        "features": features,
                        "model_name": name,
                        "parameters": {},
                        "fit_period_end": "2015-06-13",
                    },
                    root / "models" / f"{name}_validation.joblib",
                )
                preds = np.maximum(est.predict(val_df[features]), 0)
                pred_df[f"Predicted_{name}"] = preds
                comp_rows.append({
                    "model": name,
                    "parameters": "{}",
                    "mae": 500.0 + idx * 10,
                    "rmse": 700.0 + idx * 10,
                    "rmspe": 0.10 + idx * 0.01,
                    "r2": 0.95 - idx * 0.01,
                    "cv_mean_rmspe": 0.12 + idx * 0.01,
                    "cv_mean_rmse": 750.0 + idx * 10,
                    "cv_mean_mae": 520.0 + idx * 10,
                })
                for fold in (1, 2, 3):
                    cv_rows.append({
                        "model": name,
                        "parameters": "{}",
                        "fold": fold,
                        "mae": 520.0 + idx * 10,
                        "rmse": 750.0 + idx * 10,
                        "rmspe": 0.12 + idx * 0.01,
                        "r2": 0.93 - idx * 0.01,
                        "training_rows": 500,
                        "validation_rows": 96,
                        "validation_start": "2015-01-21",
                        "validation_end": "2015-03-09",
                    })

            joblib.dump(
                {
                    "model": models["lightgbm"],
                    "features": features,
                    "model_name": "lightgbm",
                    "parameters": {},
                    "fit_period_start": "2013-01-01",
                    "fit_period_end": "2015-07-31",
                },
                root / "models" / "best_model.joblib",
            )
            pred_df["PredictedSales"] = pred_df["Predicted_lightgbm"]
            pred_df["Residual"] = pred_df["PredictedSales"] - pred_df["Sales"]
            pred_df.to_parquet(root / "predictions" / "validation_predictions.parquet", index=False)

            pd.DataFrame(comp_rows).to_csv(root / "reports" / "model_comparison.csv", index=False)
            pd.DataFrame(cv_rows).to_csv(root / "reports" / "cross_validation_results.csv", index=False)
            pd.DataFrame({"Month": ["2015-06", "2015-07"], "rows": [34, 62], "mae": [500.0, 520.0], "rmspe": [0.11, 0.12]}).to_csv(
                root / "reports" / "error_analysis_by_month.csv", index=False
            )
            pd.DataFrame({"SalesLevel": ["(1k, 5k]", "(5k, 10k]"], "rows": [30, 66], "mae": [480.0, 530.0]}).to_csv(
                root / "reports" / "error_analysis_by_sales_level.csv", index=False
            )
            (root / "reports" / "evaluation_metrics.json").write_text(
                json.dumps({
                    "mae": 510.0,
                    "rmse": 710.0,
                    "rmspe": 0.11,
                    "r2": 0.94,
                    "model": "lightgbm",
                    "parameters": {},
                    "validation_start": "2015-06-14",
                    "validation_end": "2015-07-31",
                    "training_rows": 1000,
                    "validation_rows": len(val_df),
                    "feature_count": len(features),
                    "zero_sales_rows_excluded_from_rmspe": 0,
                    "cv_splits": 3,
                    "cv_test_size_days": 48,
                }),
                encoding="utf-8",
            )

            db_uri = f"sqlite:///{(root / 'test_mlflow.db').as_posix()}"
            # Run twice to verify idempotency (no duplicate active runs)
            log_rossmann_mlflow_experiment(
                root_dir=root,
                tracking_uri=db_uri,
                experiment_name=DEFAULT_EXPERIMENT_NAME,
                reset_existing_runs=True,
                log_models=False,
                chart_dpi=72,
            )
            summary = log_rossmann_mlflow_experiment(
                root_dir=root,
                tracking_uri=db_uri,
                experiment_name=DEFAULT_EXPERIMENT_NAME,
                reset_existing_runs=True,
                log_models=True,
                chart_dpi=72,
            )

            client = MlflowClient(tracking_uri=db_uri)
            active_runs = client.search_runs(experiment_ids=[summary["experiment_id"]])
            self.assertEqual(len(active_runs), 8)  # 7 models + 1 comparison run

            # Verify selected model artifact loads and predicts cleanly
            mlflow.set_tracking_uri(db_uri)
            loaded = mlflow.sklearn.load_model(f"runs:/{summary['runs']['lightgbm']}/final_model")
            preds = loaded.predict(val_df[features].head(3))
            self.assertEqual(len(preds), 3)

            # Verify charts were generated
            for chart_file in summary["charts"].values():
                self.assertTrue(Path(chart_file).exists())


if __name__ == "__main__":
    unittest.main()
