# MLflow Experiment Tracking Guide

This project uses **MLflow** (`>=3.0`, tested with `3.18.0`) with a local SQLite backend (`mlflow.db`) and local artifact store (`mlruns/`) to provide reproducible experiment tracking, model comparison, and traceable model serialization across all **seven** Rossmann forecasting models.

---

## 1. What MLflow Tracks in This Project

The MLflow integration (`src/mlflow_tracking.py`) tracks:

- **All 7 candidate models** evaluated on the identical 48-day chronological holdout (`2015-06-14` to `2015-07-31`, `53,520` rows) and 3 expanding-window `TimeSeriesSplit` CV folds.
- **Full model parameters & hyperparameters** (`algorithm_class`, `model_family`, `tuned_parameters`, all `estimator.get_params()`, feature counts, split boundaries, CV settings, and random seed).
- **Separated validation and cross-validation metrics** (`val_rmspe`, `val_rmse`, `val_mae`, `val_r2`, `cv_mean_rmspe`, `cv_std_rmspe`, `cv_fold_1..3_*`, plus measured `artifact_size_mb` and `val_inference_seconds`). Test metrics are **never** fabricated or used for selection because Kaggle's test set is unlabeled.
- **Structured artifacts per model**, including configs, CV tables, grouped error breakdowns, diagnostic plots, and serialized MLflow models with inferred input/output signatures and `input_example`s.
- **A dedicated consolidated comparison run** containing the ranked comparison table and all 11 high-resolution (`300 DPI`) presentation charts.

---

## 2. Experiment & Run Organization

- **Tracking URI:** `sqlite:///mlflow.db` (configurable via `--tracking-uri` or `MLFLOW_TRACKING_URI` environment variable)
- **Experiment Name:** `rossmann-sales-forecasting`

Inside `rossmann-sales-forecasting`, there are **8 cleanly organized active runs**:

| Run Name | Type | Role |
|---|---|---|
| `00-model-comparison-summary` | `model_comparison` | Consolidated comparison across all 7 models, tables, reports, and all 11 presentation charts |
| `01-lightgbm` | `model_evaluation` | **Selected Best Model** (`val_rmspe = 0.143344`), includes both `validation_model` and full-data `final_model` |
| `02-xgboost` | `model_evaluation` | Rank #2 by RMSPE (`0.144292`), Rank #1 by RMSE (`901.82`) and R² (`0.9437`) |
| `03-random_forest` | `model_evaluation` | Rank #3 by RMSPE (`0.148623`), `352.00 MB` serialized footprint |
| `04-hist_gradient_boosting` | `model_evaluation` | Rank #4 by RMSPE (`0.154248`), retained baseline configuration |
| `05-ridge_regression` | `model_evaluation` | Rank #5 by RMSPE (`0.211621`), `alpha=10.0` |
| `06-linear_regression` | `model_evaluation` | Rank #6 by RMSPE (`0.215043`) |
| `07-dummy_baseline` | `model_evaluation` | Rank #7 by RMSPE (`0.445722`), mean baseline |

> **Idempotency:** By default, running `python -m src.mlflow_tracking` marks previous active runs in `rossmann-sales-forecasting` as deleted before logging the fresh 8-run set, preventing duplicate clutter across repeated runs while leaving any unrelated experiments untouched. Pass `--keep-existing` if you intentionally want to retain prior runs.

---

## 3. Tracked Parameters, Metrics, and Tags

### Key Tags
- `run_type`: `model_evaluation` or `model_comparison`
- `model_name`, `display_name`, `model_family`
- `is_selected_model`: `"true"` for `lightgbm`, `"false"` otherwise
- `rank_val_rmspe`: `"1"` through `"7"`
- `selection_criterion`: `lowest_val_rmspe_tiebreak_val_rmse`

### Parameters (Per Model Run)
- **Model identity & tuning:** `model_name`, `display_name`, `algorithm_class`, `model_family`, `tuned_parameters`, and all scalar `hp_*` hyperparameters from `estimator.get_params()`.
- **Data & validation settings:** `feature_count` (`61`), `feature_groups`, `training_rows` (`963689`), `validation_rows` (`53520`), `validation_nonzero_sales_rows` (`45884`), `validation_zero_sales_rows` (`7636`), `validation_start` (`2015-06-14`), `validation_end` (`2015-07-31`), `forecast_horizon_days` (`48`), `min_causal_lag_days` (`49`), `cv_strategy` (`TimeSeriesSplit_grouped_by_date`), `cv_splits` (`3`), `cv_test_size_days` (`48`), `random_state` (`42`), `test_set_labeled` (`False`).

### Metrics (Per Model Run)
- **Holdout validation:** `val_rmspe`, `val_rmse`, `val_mae`, `val_r2`, `val_mean_residual`, `val_median_abs_error`
- **Cross-validation (best candidate):** `cv_mean_rmspe`, `cv_std_rmspe`, `cv_mean_rmse`, `cv_mean_mae`, `cv_mean_r2`, plus fold-level `cv_fold_{1,2,3}_{rmspe,rmse,mae,r2}`
- **Rank & operational footprint:** `rank_val_rmspe`, `rank_val_rmse`, `rank_val_mae`, `rank_val_r2`, `artifact_size_mb`, `val_inference_seconds` (plus `training_time_seconds` when run live via `python -m src.evaluation`).

---

## 4. Artifact Structure

### Per-Model Run Artifacts (`01-lightgbm` … `07-dummy_baseline`)
- `config/model_config.json` — algorithm metadata, hyperparameters, and ordered 61-feature schema
- `evaluation/evaluation_summary.json` — consolidated holdout & CV metrics
- `evaluation/cv_folds.csv` — all CV candidate & fold records for that model
- `evaluation/error_by_store.csv`, `error_by_month.csv`, `error_by_sales_level.csv` — per-model holdout error breakdowns
- `evaluation/feature_importance.csv` — split importances (tree models) or standardized coefficients (linear/ridge)
- `evaluation/validation_predictions_sample.csv` — 1,000-row sample of holdout predictions & residuals
- `plots/actual_vs_predicted.png`, `plots/residual_distribution.png`, `plots/feature_importance.png`
- `validation_model` — MLflow `sklearn` model (`cloudpickle`) with schema signature, `input_example`, and pinned `pip_requirements`
- *(Selected model `01-lightgbm` only):*
  - `final_model` — full-data refit (`models/best_model.joblib`, trained on all `1,017,209` rows) with signature & `input_example`
  - `predictions/validation_predictions.parquet`, `predictions/test_predictions.csv`, `predictions/test_predictions_summary.json`

### Consolidated Comparison Run Artifacts (`00-model-comparison-summary`)
- `tables/model_comparison_full.csv` & `tables/model_comparison.csv`
- `tables/cross_validation_results.csv` & `tables/error_analysis_by_*.csv`
- `reports/evaluation_metrics.json`, `reports/model_training_evaluation_report.md`, `MODEL_COMPARISON_REPORT.md`, `ML_Model_Comparison_Report.md`
- `charts/` — all 11 high-resolution (`300 DPI`) PNG charts matching `img_presen_ml/`
- `predictions/validation_predictions.parquet`

---

## 5. Launching the MLflow UI & Comparing Models

Start the MLflow Tracking UI from the repository root:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser:

1. Select experiment **`rossmann-sales-forecasting`**.
2. You will see all **8 runs** (`00-model-comparison-summary` and `01-lightgbm` through `07-dummy_baseline`).
3. Select the 7 model runs (`01`–`07`) and click **Compare** to inspect side-by-side parallel coordinates, scatter plots, metric tables (`val_rmspe`, `val_rmse`, `val_mae`, `val_r2`, `cv_mean_rmspe`), and hyperparameters.
4. Click **`00-model-comparison-summary`** → **Artifacts** → `charts/` or `tables/` to view every presentation chart and CSV directly in the UI.
5. Click **`01-lightgbm`** → **Artifacts** to inspect or download `validation_model`, `final_model`, feature importances, and test forecast summaries.

---

## 6. Loading a Logged Model Programmatically

```python
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()
exp = client.get_experiment_by_name("rossmann-sales-forecasting")

# Find the selected LightGBM run
runs = client.search_runs(
    experiment_ids=[exp.experiment_id],
    filter_string="tags.is_selected_model = 'true'",
)
selected_run_id = runs[0].info.run_id

# Load the full-data production model (or replace 'final_model' with 'validation_model')
model = mlflow.sklearn.load_model(f"runs:/{selected_run_id}/final_model")

# Score sample rows using the 61 numeric predictor columns
sample = pd.read_parquet("data/processed/test_processed.parquet").head(5)
features = [c for c in sample.columns if c not in {"Id", "Store", "Date"}]
preds = model.predict(sample[features]).clip(min=0)
print(preds)
```

---

## 7. Reproducing the Experiment

### Option A — Rebuild MLflow & Presentation Charts from Existing Saved Models (Fast, No Retraining)

```powershell
.\.venv\Scripts\python.exe -m src.mlflow_tracking
```

This reads `models/*.joblib`, `predictions/validation_predictions.parquet`, `reports/model_comparison.csv`, `reports/cross_validation_results.csv`, and `reports/evaluation_metrics.json`, regenerates `img_presen_ml/`, and rebuilds the 8-run MLflow experiment.

### Option B — Full End-to-End Retraining + Evaluation + MLflow Logging

```powershell
.\.venv\Scripts\python.exe -m src.feature_engineering
.\.venv\Scripts\python.exe -m src.evaluation
```

`src.evaluation` runs 3-fold expanding CV, holdout evaluation, error analysis, full-data refitting, and automatically invokes `src.mlflow_tracking.log_rossmann_mlflow_experiment(...)` (including live `training_time_seconds`).
