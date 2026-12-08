"""Chronological model tuning, evaluation, error analysis, and forecasting."""

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
PREDICTION_DIR = ROOT / "predictions"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
TARGET = "Sales"
IDENTIFIERS = {"Store", "Date"}
FORECAST_HORIZON_DAYS = 48    
CV_SPLITS = 3
RANDOM_STATE = 42
N_JOBS = max(1, min(4, os.cpu_count() or 1))


def rmspe(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Rossmann RMSPE, excluding zero-sales rows where the ratio is undefined."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    nonzero = actual != 0
    if not nonzero.any():
        return float("nan")
    return float(np.sqrt(np.mean(np.square(
        (actual[nonzero] - predicted[nonzero]) / actual[nonzero]
    ))))


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics on original-scale, non-negative predictions."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.maximum(np.asarray(predicted, dtype=float), 0)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "rmspe": rmspe(actual, predicted),
        "r2": float(r2_score(actual, predicted)),
    }


def chronological_splits(
    frame: pd.DataFrame,
    n_splits: int = CV_SPLITS,
    test_size_days: int = FORECAST_HORIZON_DAYS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split by unique dates so stores from one date never cross a fold boundary."""
    dates = pd.DatetimeIndex(frame["Date"].drop_duplicates().sort_values())
    if len(dates) <= n_splits * test_size_days:
        raise ValueError(
            f"Need more than {n_splits * test_size_days} unique dates for "
            f"{n_splits} folds of {test_size_days} days"
        )
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size_days)
    splits = []
    row_dates = pd.DatetimeIndex(frame["Date"])
    for training_dates, validation_dates in splitter.split(dates):
        train_mask = row_dates.isin(dates[training_dates])
        validation_mask = row_dates.isin(dates[validation_dates])
        train_indices = np.flatnonzero(train_mask)
        validation_indices = np.flatnonzero(validation_mask)
        if not len(train_indices) or not len(validation_indices):
            raise ValueError("A chronological cross-validation fold is empty")
        if row_dates[train_indices].max() >= row_dates[validation_indices].min():
            raise ValueError("Chronological cross-validation dates overlap")
        splits.append((train_indices, validation_indices))
    return splits


def _model_candidates() -> dict[str, list[dict[str, Any]]]:
    """Small, explicit candidate grids suitable for reproducible local tuning."""
    return {
        "dummy_baseline": [{}],
        "linear_regression": [{}],
        "ridge_regression": [{"alpha": 1.0}, {"alpha": 10.0}],
        "hist_gradient_boosting": [{
            "learning_rate": 0.08,
            "max_iter": 120,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        }],
        "random_forest": [
            {"max_depth": 18},
            {"max_depth": 26},
        ],
        "lightgbm": [
            {"num_leaves": 31},
            {"num_leaves": 63},
        ],
        "xgboost": [
            {"max_depth": 6},
            {"max_depth": 8},
        ],
    }


def _make_model(name: str, params: dict[str, Any]):
    if name == "dummy_baseline":
        return DummyRegressor(strategy="mean")
    if name == "linear_regression":
        return make_pipeline(
            StandardScaler(), LinearRegression(n_jobs=N_JOBS)
        )
    if name == "ridge_regression":
        return make_pipeline(
            StandardScaler(), Ridge(alpha=params["alpha"], solver="lsqr")
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=params["learning_rate"],
            max_iter=params["max_iter"],
            max_leaf_nodes=params["max_leaf_nodes"],
            l2_regularization=params["l2_regularization"],
            random_state=RANDOM_STATE,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=40,
            max_depth=params["max_depth"],
            max_features=0.8,
            min_samples_leaf=2,
            max_samples=0.25,
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
        )
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="regression",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=params["num_leaves"],
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
            verbosity=-1,
        )
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            n_estimators=150,
            learning_rate=0.05,
            max_depth=params["max_depth"],
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=N_JOBS,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model: {name}")


def _tune_models(
    train: pd.DataFrame,
    features: list[str],
    target: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    best: dict[str, dict[str, Any]] = {}
    cv_records = []
    for model_name, candidates in _model_candidates().items():
        candidate_results = []
        for params in candidates:
            fold_metrics = []
            for fold_number, (train_indices, validation_indices) in enumerate(splits, 1):
                print(
                    f"CV: {model_name} params={params} "
                    f"fold={fold_number}/{len(splits)}",
                    flush=True,
                )
                model = _make_model(model_name, params)
                model.fit(
                    train.iloc[train_indices][features],
                    target[train_indices],
                )
                predictions = np.maximum(
                    model.predict(train.iloc[validation_indices][features]), 0
                )
                metrics = calculate_metrics(target[validation_indices], predictions)
                fold_metrics.append(metrics)
                cv_records.append({
                    "model": model_name,
                    "parameters": json.dumps(params, sort_keys=True),
                    "fold": fold_number,
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "rmspe": metrics["rmspe"],
                    "r2": metrics["r2"],
                    "training_rows": len(train_indices),
                    "validation_rows": len(validation_indices),
                    "validation_start": str(
                        train.iloc[validation_indices]["Date"].min().date()
                    ),
                    "validation_end": str(
                        train.iloc[validation_indices]["Date"].max().date()
                    ),
                })
            candidate_results.append({
                "params": params,
                "mean_rmspe": float(np.mean([m["rmspe"] for m in fold_metrics])),
                "mean_rmse": float(np.mean([m["rmse"] for m in fold_metrics])),
                "mean_mae": float(np.mean([m["mae"] for m in fold_metrics])),
            })
        best[model_name] = min(
            candidate_results,
            key=lambda result: (result["mean_rmspe"], result["mean_rmse"]),
        )
    return best, cv_records


def _write_error_analysis(
    predictions: pd.DataFrame,
    selected_model: str,
) -> dict[str, pd.DataFrame]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    analysis = predictions.copy()
    analysis["Residual"] = analysis["PredictedSales"] - analysis[TARGET]
    analysis["AbsoluteError"] = analysis["Residual"].abs()
    analysis["SquaredError"] = analysis["Residual"].pow(2)
    percentage_squared_error = np.full(len(analysis), np.nan, dtype=float)
    nonzero_sales = analysis[TARGET].to_numpy() != 0
    percentage_squared_error[nonzero_sales] = (
        analysis.loc[nonzero_sales, "Residual"].to_numpy()
        / analysis.loc[nonzero_sales, TARGET].to_numpy()
    ) ** 2
    analysis["PercentageSquaredError"] = percentage_squared_error
    analysis["Month"] = analysis["Date"].dt.to_period("M").astype(str)
    analysis["SalesLevel"] = pd.cut(
        analysis[TARGET],
        bins=[-0.01, 0, 1000, 5000, 10000, 15000, 20000, np.inf],
        labels=[
            "zero", "(0, 1k]", "(1k, 5k]", "(5k, 10k]",
            "(10k, 15k]", "(15k, 20k]", ">20k",
        ],
        include_lowest=True,
    )

    def summarize(grouped: Any) -> pd.DataFrame:
        result = grouped.agg(
            rows=("AbsoluteError", "size"),
            mae=("AbsoluteError", "mean"),
            rmse=("SquaredError", lambda values: np.sqrt(values.mean())),
            mean_residual=("Residual", "mean"),
            median_absolute_error=("AbsoluteError", "median"),
            rmspe=("PercentageSquaredError", lambda values: np.sqrt(values.mean())),
        ).reset_index()
        return result

    by_store = summarize(analysis.groupby("Store", observed=True, sort=True))
    by_month = summarize(analysis.groupby("Month", observed=True, sort=True))
    by_sales_level = summarize(
        analysis.groupby("SalesLevel", observed=True, sort=True)
    )
    by_store.to_csv(REPORT_DIR / "error_analysis_by_store.csv", index=False)
    by_month.to_csv(REPORT_DIR / "error_analysis_by_month.csv", index=False)
    by_sales_level.to_csv(REPORT_DIR / "error_analysis_by_sales_level.csv", index=False)

    plt.figure(figsize=(9, 5))
    plt.hist(analysis["Residual"], bins=70, color="#4472C4", alpha=0.85)
    plt.axvline(0, color="black", linewidth=1)
    plt.xlabel("Predicted sales - actual sales")
    plt.ylabel("Validation rows")
    plt.title(f"Validation residual distribution: {selected_model}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "validation_residual_distribution.png", dpi=150)
    plt.close()

    _, axis = plt.subplots(figsize=(9, 5))
    axis.plot(by_month["Month"], by_month["mae"], marker="o")
    axis.set(title="Validation MAE by month", xlabel="Month", ylabel="MAE")
    axis.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "validation_error_by_month.png", dpi=150)
    plt.close()

    _, axis = plt.subplots(figsize=(9, 5))
    axis.bar(by_sales_level["SalesLevel"].astype(str), by_sales_level["mae"])
    axis.set(title="Validation MAE by actual sales level", xlabel="Actual sales", ylabel="MAE")
    axis.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "validation_error_by_sales_level.png", dpi=150)
    plt.close()

    worst_stores = by_store.nlargest(15, "mae").sort_values("mae")
    _, axis = plt.subplots(figsize=(9, 6))
    axis.barh(worst_stores["Store"].astype(str), worst_stores["mae"])
    axis.set(title="15 stores with highest validation MAE", xlabel="MAE", ylabel="Store")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "validation_error_by_store.png", dpi=150)
    plt.close()
    return {"store": by_store, "month": by_month, "sales_level": by_sales_level}


def _render_report(
    comparison: pd.DataFrame,
    cv_results: pd.DataFrame,
    selected_model: str,
    selected_params: dict[str, Any],
    metrics: dict[str, Any],
    errors: dict[str, pd.DataFrame],
    feature_count: int,
) -> str:
    comparison_columns = ["model", "mae", "rmse", "rmspe", "r2"]
    comparison_table = _markdown_table(
        comparison[comparison_columns], float_columns={"mae", "rmse", "rmspe", "r2"}
    )
    candidate_summary = (
        cv_results.groupby(["model", "parameters"], as_index=False)
        .agg(
            folds=("fold", "nunique"),
            mean_cv_rmspe=("rmspe", "mean"),
        )
    )
    best_candidate_rows = candidate_summary.groupby("model")[
        "mean_cv_rmspe"
    ].idxmin()
    cv_summary = candidate_summary.loc[best_candidate_rows].copy()
    candidate_counts = cv_results.groupby("model")["parameters"].nunique()
    cv_summary.insert(
        1, "parameter_candidates",
        cv_summary["model"].map(candidate_counts).astype(int),
    )
    cv_summary = cv_summary[
        ["model", "parameter_candidates", "folds", "mean_cv_rmspe"]
    ].sort_values("model")
    cv_summary = _markdown_table(cv_summary, float_columns={"mean_cv_rmspe"})
    best_month = errors["month"].sort_values("mae", ascending=False).iloc[0]
    best_store = errors["store"].sort_values("mae", ascending=False).iloc[0]
    best_sales_level = errors["sales_level"].sort_values("mae", ascending=False).iloc[0]
    validation_period = (
        f"{metrics['validation_start']} to {metrics['validation_end']}"
    )
    return f"""# Rossmann Model Training and Evaluation

## Summary

The selected model is **{selected_model}**, chosen by the lowest validation
RMSPE (the Rossmann competition metric) on the untouched chronological
holdout. It was tuned using only earlier training dates, then refit on all
labeled rows for final test forecasting.

| Selected model result | Value |
|---|---:|
| Validation period | {validation_period} |
| Validation rows | {metrics['validation_rows']:,} |
| Training rows before holdout | {metrics['training_rows']:,} |
| Predictors | {feature_count} |
| MAE | {metrics['mae']:.4f} |
| RMSE | {metrics['rmse']:.4f} |
| RMSPE (non-zero sales) | {metrics['rmspe']:.4f} |
| R² | {metrics['r2']:.4f} |
| Selected hyperparameters | `{json.dumps(selected_params, sort_keys=True)}` |

## Data and leakage controls

- Inputs are the existing `data/processed/` train, validation, full-train, and
  test Parquet files. Cleaned data and feature generation are not modified.
- `Store` and `Date` are retained only as identifiers; `Sales` is the target.
  `Customers` is not present in the predictor set.
- The final 48 days (2015-06-14 through 2015-07-31) are reserved for model
  comparison. Hyperparameter tuning uses the pre-holdout training partition
  only.
- Three expanding-window `TimeSeriesSplit` folds each validate on 48 unique
  calendar dates. Rows are grouped by date before splitting, preventing stores
  from the same date from crossing a fold boundary.
- The feature pipeline's 49-day minimum sales lag exceeds the 48-day forecast
  horizon. Features, standardization, and model fitting are constrained to
  each fold's training period; target, identifiers, and test labels are never
  model inputs.
- Negative sales predictions are clipped to zero before scoring and submission.
  RMSPE excludes rows with zero actual sales because percentage error is
  undefined there.

## Experiments and validation comparison

Compared the mean dummy baseline, standardized linear regression, standardized
Ridge regression, the previous HistGradientBoosting baseline, Random Forest,
LightGBM, and XGBoost. Ridge, Random Forest, LightGBM, and XGBoost were
selected from two explicit parameter candidates using mean fold RMSPE; the
dummy, linear, and retained HistGradientBoosting baseline have no tuned
hyperparameters. Fold-level metrics and settings are in
`reports/cross_validation_results.csv`.

The Random Forest uses 40 trees with 25% bootstrap samples, `max_features=0.8`,
and `min_samples_leaf=2` (depth candidates 18 and 26). LightGBM uses 200
boosting rounds at learning rate 0.05 (31 and 63 leaves). XGBoost uses 150
histogram boosting rounds at learning rate 0.05 (depths 6 and 8). The retained
HistGradientBoosting baseline uses the previous project's 120 iterations,
learning rate 0.08, 31 leaf nodes, and L2 regularization 1.0.

{comparison_table}

Cross-validation search summary:

{cv_summary}

The comparison table reports each tuned model's holdout scores, using its best
cross-validated parameter setting. The holdout is used for model selection and
is therefore not an unbiased estimate of performance after this comparison.

## Residual and error analysis

The saved validation predictions include residuals (prediction minus actual).
Detailed grouped results are saved in `reports/error_analysis_by_store.csv`,
`reports/error_analysis_by_month.csv`, and
`reports/error_analysis_by_sales_level.csv`.

- Highest monthly MAE: {best_month['Month']} (MAE {best_month['mae']:.2f},
  mean residual {best_month['mean_residual']:.2f}, {int(best_month['rows']):,} rows).
- Highest per-store MAE: store {int(best_store['Store'])} (MAE
  {best_store['mae']:.2f}, mean residual {best_store['mean_residual']:.2f},
  {int(best_store['rows']):,} rows).
- Highest sales-level MAE: {best_sales_level['SalesLevel']} (MAE
  {best_sales_level['mae']:.2f}, mean residual
  {best_sales_level['mean_residual']:.2f}, {int(best_sales_level['rows']):,} rows).

Figures under `reports/figures/` show residual distribution and errors by
month, store, and actual sales level. RMSPE is also included in each grouped
CSV and is null where a group has no non-zero actual sales.

## Reproducible outputs

Run `python -m src.evaluation` from the repository root. The workflow saves:

- Per-model validation-fit artifacts in `models/` and the selected all-data
  refit as `models/best_model.joblib`.
- `predictions/validation_predictions.parquet` with actuals, per-model
  predictions, and selected-model residuals.
- `predictions/test_predictions.csv` in Kaggle `Id,Sales` format.
- `reports/model_comparison.csv`, `reports/cross_validation_results.csv`,
  `reports/evaluation_metrics.json`, grouped error-analysis CSVs, this report,
  and four PNG visualizations.
- MLflow run metrics and artifacts in the local `mlflow.db` tracking store.

Random seeds are fixed. The same chronological splits, candidate grids, and
feature schema are recreated on every run.

## Limitations

- Model selection uses one 48-day holdout after CV tuning, so reported
  holdout metrics are useful for comparison but can be optimistic after
  repeated project iterations.
- Three 48-day CV windows provide limited coverage of longer seasonal cycles.
- Candidate grids are intentionally compact to keep the million-row experiment
  reproducible on a local machine; broader search or early-stopping studies
  may improve accuracy at additional compute cost.
- RMSPE is unstable for small actual sales and undefined at zero. Zero-sales
  rows are excluded from RMSPE but remain included in MAE, RMSE, and R².
- Test predictions have no ground-truth labels in this repository; test-period
  accuracy cannot be measured here.
"""


def _log_mlflow_run(
    metrics: dict[str, Any],
    selected_model: str,
    selected_params: dict[str, Any],
    feature_count: int,
    validation_model: Any,
    final_model: Any,
) -> None:
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("rossmann-sales-forecasting")
    with mlflow.start_run(run_name="chronological-model-comparison"):
        mlflow.log_params({
            "selected_model": selected_model,
            "selected_parameters": json.dumps(selected_params, sort_keys=True),
            "feature_count": feature_count,
            "cv_splits": CV_SPLITS,
            "cv_test_size_days": FORECAST_HORIZON_DAYS,
            "validation_start": metrics["validation_start"],
            "validation_end": metrics["validation_end"],
            "random_state": RANDOM_STATE,
        })
        mlflow.log_metrics({
            name: value for name, value in metrics.items()
            if isinstance(value, (int, float)) and np.isfinite(value)
        })
        mlflow.sklearn.log_model(
            validation_model,
            artifact_path="validation_model",
            serialization_format="cloudpickle",
        )
        mlflow.sklearn.log_model(
            final_model,
            artifact_path="final_model",
            serialization_format="cloudpickle",
        )
        artifact_paths = [
            REPORT_DIR / "model_comparison.csv",
            REPORT_DIR / "cross_validation_results.csv",
            REPORT_DIR / "evaluation_metrics.json",
            REPORT_DIR / "error_analysis_by_store.csv",
            REPORT_DIR / "error_analysis_by_month.csv",
            REPORT_DIR / "error_analysis_by_sales_level.csv",
            REPORT_DIR / "model_training_evaluation_report.md",
            PREDICTION_DIR / "validation_predictions.parquet",
        ]
        artifact_paths.extend(FIGURE_DIR.glob("validation_*.png"))
        for path in artifact_paths:
            mlflow.log_artifact(str(path))


def _markdown_table(
    frame: pd.DataFrame, float_columns: set[str] | None = None
) -> str:
    """Render a small Markdown table without an optional tabulate dependency."""
    float_columns = float_columns or set()
    headers = [str(column) for column in frame.columns]
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append([
            f"{value:.4f}" if column in float_columns else str(value)
            for column, value in zip(headers, row)
        ])
    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    header_line = "| " + " | ".join(
        header.ljust(widths[index]) for index, header in enumerate(headers)
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(row)
        ) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def run_evaluation() -> dict[str, Any]:
    """Tune candidates, compare on the chronological holdout, and forecast test."""
    train = pd.read_parquet(DATA / "train_split_processed.parquet")
    valid = pd.read_parquet(DATA / "val_split_processed.parquet")
    full_train = pd.read_parquet(DATA / "train_processed.parquet")
    test = pd.read_parquet(DATA / "test_processed.parquet")
    features = [
        column for column in train.columns
        if column not in IDENTIFIERS | {TARGET, "Id"}
    ]
    if features != [
        column for column in valid.columns
        if column not in IDENTIFIERS | {TARGET, "Id"}
    ]:
        raise ValueError("Training and validation feature schemas do not match")
    if features != [
        column for column in full_train.columns
        if column not in IDENTIFIERS | {TARGET, "Id"}
    ]:
        raise ValueError("Training and full-training feature schemas do not match")
    if features != [
        column for column in test.columns
        if column not in IDENTIFIERS | {TARGET, "Id"}
    ]:
        raise ValueError("Training and test feature schemas do not match")
    if "Customers" in features or not all(
        pd.api.types.is_numeric_dtype(train[column]) for column in features
    ):
        raise ValueError("Predictors must be numeric and must exclude Customers")
    if train["Date"].max() >= valid["Date"].min():
        raise ValueError("The training and validation periods are not chronological")
    if valid["Date"].nunique() != FORECAST_HORIZON_DAYS:
        raise ValueError("Validation must cover exactly the configured 48-day horizon")
    if train[features].isna().any().any() or valid[features].isna().any().any():
        raise ValueError("Model predictors contain missing values")

    target = train[TARGET].to_numpy(dtype=np.float32)
    splits = chronological_splits(train)
    best_by_model, cv_records = _tune_models(train, features, target, splits)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    actual = valid[TARGET].to_numpy(dtype=float)
    validation_predictions = valid[list(IDENTIFIERS)].copy()
    validation_predictions[TARGET] = actual
    comparison_records = []
    validation_models = {}
    for model_name, tuning in best_by_model.items():
        print(f"Holdout evaluation: {model_name}", flush=True)
        model = _make_model(model_name, tuning["params"])
        model.fit(train[features], target)
        predicted = np.maximum(model.predict(valid[features]), 0)
        metrics = calculate_metrics(actual, predicted)
        validation_predictions[f"Predicted_{model_name}"] = predicted
        comparison_records.append({
            "model": model_name,
            "parameters": json.dumps(tuning["params"], sort_keys=True),
            **metrics,
            "cv_mean_rmspe": tuning["mean_rmspe"],
            "cv_mean_rmse": tuning["mean_rmse"],
            "cv_mean_mae": tuning["mean_mae"],
        })
        validation_models[model_name] = model
        joblib.dump(
            {
                "model": model,
                "features": features,
                "model_name": model_name,
                "parameters": tuning["params"],
                "fit_period_end": str(train["Date"].max().date()),
            },
            MODEL_DIR / f"{model_name}_validation.joblib",
        )

    comparison = pd.DataFrame(comparison_records).sort_values(
        ["rmspe", "rmse"], ascending=[True, True]
    ).reset_index(drop=True)
    selected_model = str(comparison.iloc[0]["model"])
    selected_params = best_by_model[selected_model]["params"]
    selected_validation_model = validation_models[selected_model]
    best_prediction = validation_predictions[f"Predicted_{selected_model}"].to_numpy()
    validation_predictions["PredictedSales"] = best_prediction
    validation_predictions["Residual"] = best_prediction - actual
    metrics = calculate_metrics(actual, best_prediction)
    metrics.update({
        "model": selected_model,
        "parameters": selected_params,
        "validation_start": str(valid["Date"].min().date()),
        "validation_end": str(valid["Date"].max().date()),
        "training_rows": int(len(train)),
        "validation_rows": int(len(valid)),
        "feature_count": len(features),
        "zero_sales_rows_excluded_from_rmspe": int(np.count_nonzero(actual == 0)),
        "cv_splits": CV_SPLITS,
        "cv_test_size_days": FORECAST_HORIZON_DAYS,
    })
    comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    cv_results = pd.DataFrame(cv_records)
    cv_results.to_csv(REPORT_DIR / "cross_validation_results.csv", index=False)
    validation_predictions.to_parquet(
        PREDICTION_DIR / "validation_predictions.parquet", index=False
    )
    errors = _write_error_analysis(validation_predictions, selected_model)

    print(f"Refitting selected model on all labeled rows: {selected_model}", flush=True)
    final_model = _make_model(selected_model, selected_params)
    final_model.fit(full_train[features], full_train[TARGET].to_numpy(dtype=np.float32))
    joblib.dump(
        {
            "model": final_model,
            "features": features,
            "model_name": selected_model,
            "parameters": selected_params,
            "fit_period_start": str(full_train["Date"].min().date()),
            "fit_period_end": str(full_train["Date"].max().date()),
        },
        MODEL_DIR / "best_model.joblib",
    )
    test_predictions = np.maximum(final_model.predict(test[features]), 0)
    test_output = test[["Id"]].copy()
    test_output["Sales"] = test_predictions
    test_output.sort_values("Id").to_csv(
        PREDICTION_DIR / "test_predictions.csv", index=False
    )
    REPORT_DIR.joinpath("evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = _render_report(
        comparison, cv_results, selected_model, selected_params,
        metrics, errors, len(features),
    )
    report_path = REPORT_DIR / "model_training_evaluation_report.md"
    report_path.write_text(report, encoding="utf-8")

    _log_mlflow_run(
        metrics,
        selected_model,
        selected_params,
        len(features),
        selected_validation_model,
        final_model,
    )

    print(json.dumps(metrics, indent=2))
    print(f"Saved final model: {MODEL_DIR / 'best_model.joblib'}")
    print(f"Saved test predictions: {PREDICTION_DIR / 'test_predictions.csv'}")
    print(f"Saved report: {report_path}")
    return metrics


if __name__ == "__main__":
    run_evaluation()
