"""Modular, reproducible MLflow tracking and model-comparison system for Rossmann."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.presentation_visualizations import (
    MODEL_FAMILIES,
    display_name,
    generate_per_model_artifacts,
    generate_presentation_charts,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_NAME = "rossmann-sales-forecasting"
DEFAULT_DB_PATH = ROOT / "mlflow.db"
DEFAULT_ARTIFACT_ROOT = ROOT / "mlruns"
DEFAULT_PRESENTATION_DIR = ROOT / "img_presen_ml"


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resolve configurable MLflow tracking URI (argument > env var > sqlite:///mlflow.db)."""
    if tracking_uri:
        return tracking_uri
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


def _ensure_experiment(
    client: Any,
    experiment_name: str,
    artifact_root: Path | None = None,
) -> str:
    """Get or create the target MLflow experiment without touching unrelated experiments."""
    import mlflow

    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        if existing.lifecycle_stage == "deleted":
            client.restore_experiment(existing.experiment_id)
        return existing.experiment_id

    art_dir = (artifact_root or DEFAULT_ARTIFACT_ROOT).resolve()
    art_dir.mkdir(parents=True, exist_ok=True)
    experiment_id = mlflow.create_experiment(
        name=experiment_name,
        artifact_location=art_dir.as_uri(),
    )
    client.set_experiment_tag(
        experiment_id,
        "project",
        "Rossmann Store Sales Forecasting (48-Day Chronological Horizon)",
    )
    client.set_experiment_tag(
        experiment_id,
        "selection_metric",
        "val_rmspe (non-zero sales), tie-breaker val_rmse",
    )
    client.set_experiment_tag(
        experiment_id,
        "leakage_controls",
        "61 numeric predictors, min 49-day sales lag, Customers excluded, chronological split at 2015-06-14",
    )
    return experiment_id


def _clean_existing_project_runs(client: Any, experiment_id: str) -> int:
    """Mark prior active runs in the target experiment as deleted for idempotency."""
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        max_results=500,
    )
    deleted = 0
    for run in runs:
        client.delete_run(run.info.run_id)
        deleted += 1
    return deleted


def _build_pip_requirements() -> list[str]:
    """Build exact pinned pip requirements once to avoid slow repeated MLflow env inference."""
    from importlib import metadata

    packages = ["mlflow", "scikit-learn", "lightgbm", "xgboost", "pandas", "numpy", "cloudpickle"]
    reqs: list[str] = []
    for pkg in packages:
        try:
            reqs.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            continue
    return reqs


def _sanitize_estimator_params(estimator: Any) -> dict[str, str]:
    """Extract scalar estimator parameters safely within MLflow parameter limits."""
    if not hasattr(estimator, "get_params"):
        return {}
    raw = estimator.get_params(deep=True)
    cleaned: dict[str, str] = {}
    for key, val in sorted(raw.items()):
        if callable(val):
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            text = str(val)
            if len(text) <= 450:
                cleaned[f"hp_{key}"] = text
    return cleaned


def _compute_error_tables(
    val_df: pd.DataFrame, pred_col: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-store, per-month, and per-sales-level error tables for a model."""
    work = pd.DataFrame({
        "Store": val_df["Store"],
        "Date": pd.to_datetime(val_df["Date"]),
        "Sales": val_df["Sales"].to_numpy(dtype=float),
        "Predicted": val_df[pred_col].to_numpy(dtype=float),
    })
    work["Residual"] = work["Predicted"] - work["Sales"]
    work["AbsoluteError"] = work["Residual"].abs()
    work["SquaredError"] = work["Residual"].pow(2)
    pct_sq = np.full(len(work), np.nan, dtype=float)
    nz = work["Sales"].to_numpy() != 0
    pct_sq[nz] = (work.loc[nz, "Residual"].to_numpy() / work.loc[nz, "Sales"].to_numpy()) ** 2
    work["PercentageSquaredError"] = pct_sq
    work["Month"] = work["Date"].dt.to_period("M").astype(str)
    work["SalesLevel"] = pd.cut(
        work["Sales"],
        bins=[-0.01, 0, 1000, 5000, 10000, 15000, 20000, np.inf],
        labels=["zero", "(0, 1k]", "(1k, 5k]", "(5k, 10k]", "(10k, 15k]", "(15k, 20k]", ">20k"],
        include_lowest=True,
    )

    def _agg(grouped: Any) -> pd.DataFrame:
        return grouped.agg(
            rows=("AbsoluteError", "size"),
            mae=("AbsoluteError", "mean"),
            rmse=("SquaredError", lambda v: float(np.sqrt(v.mean()))),
            mean_residual=("Residual", "mean"),
            median_absolute_error=("AbsoluteError", "median"),
            rmspe=("PercentageSquaredError", lambda v: float(np.sqrt(v.mean())) if v.notna().any() else float("nan")),
        ).reset_index()

    return (
        _agg(work.groupby("Store", observed=True, sort=True)),
        _agg(work.groupby("Month", observed=True, sort=True)),
        _agg(work.groupby("SalesLevel", observed=True, sort=True)),
    )


def _measure_inference_seconds(
    estimator: Any, features_df: pd.DataFrame
) -> float:
    """Measure batch prediction latency on the validation feature matrix."""
    t0 = time.perf_counter()
    _ = estimator.predict(features_df)
    return float(time.perf_counter() - t0)


def _extract_feature_importance_table(
    estimator: Any, feature_names: list[str]
) -> pd.DataFrame | None:
    """Extract feature importance or absolute standardized coefficient table when supported."""
    if hasattr(estimator, "feature_importances_"):
        return pd.DataFrame({
            "feature": feature_names,
            "importance": np.asarray(estimator.feature_importances_, dtype=float),
            "importance_type": "split_or_impurity_importance",
        }).sort_values("importance", ascending=False).reset_index(drop=True)
    if hasattr(estimator, "named_steps"):
        for step in estimator.named_steps.values():
            if hasattr(step, "coef_"):
                coef = np.asarray(step.coef_, dtype=float).ravel()
                return pd.DataFrame({
                    "feature": feature_names,
                    "coefficient": coef,
                    "abs_coefficient": np.abs(coef),
                    "importance_type": "standardized_linear_coefficient",
                }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float).ravel()
        return pd.DataFrame({
            "feature": feature_names,
            "coefficient": coef,
            "abs_coefficient": np.abs(coef),
            "importance_type": "linear_coefficient",
        }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    return None


def log_rossmann_mlflow_experiment(
    *,
    root_dir: Path = ROOT,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    presentation_dir: Path | None = None,
    reset_existing_runs: bool = True,
    training_durations: dict[str, float] | None = None,
    log_models: bool = True,
    chart_dpi: int = 300,
) -> dict[str, Any]:
    """Build or rebuild the full 7-model MLflow experiment from saved project artifacts.

    Loads existing trained models, validation predictions, cross-validation logs,
    and evaluation summaries without retraining models. Generates presentation-ready
    charts and logs one run per model plus a consolidated comparison run.
    """
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    model_dir = root_dir / "models"
    pred_dir = root_dir / "predictions"
    report_dir = root_dir / "reports"
    data_dir = root_dir / "data" / "processed"
    pres_dir = presentation_dir or (root_dir / "img_presen_ml")

    comparison_path = report_dir / "model_comparison.csv"
    cv_path = report_dir / "cross_validation_results.csv"
    eval_metrics_path = report_dir / "evaluation_metrics.json"
    val_preds_path = pred_dir / "validation_predictions.parquet"
    val_split_path = data_dir / "val_split_processed.parquet"
    best_model_path = model_dir / "best_model.joblib"

    for required in (
        comparison_path,
        cv_path,
        eval_metrics_path,
        val_preds_path,
        val_split_path,
        best_model_path,
    ):
        if not required.exists():
            raise FileNotFoundError(f"Required project artifact not found: {required}")

    comparison_df = pd.read_csv(comparison_path).sort_values(
        ["rmspe", "rmse"], ascending=[True, True]
    ).reset_index(drop=True)
    cv_df = pd.read_csv(cv_path)
    eval_meta = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
    val_preds_df = pd.read_parquet(val_preds_path)
    val_split_df = pd.read_parquet(val_split_path)

    selected_model = str(eval_meta["model"])
    selected_params = eval_meta["parameters"]

    # Load all 7 validation model bundles and measure actual artifact sizes & inference latencies
    bundles: dict[str, dict[str, Any]] = {}
    artifact_sizes_mb: dict[str, float] = {}
    inference_seconds: dict[str, float] = {}
    for row in comparison_df.itertuples():
        m_key = str(row.model)
        bundle_path = model_dir / f"{m_key}_validation.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing trained validation model artifact: {bundle_path}")
        bundle = joblib.load(bundle_path)
        bundles[m_key] = bundle
        artifact_sizes_mb[m_key] = round(bundle_path.stat().st_size / (1024 * 1024), 4)
        features = list(bundle["features"])
        inference_seconds[m_key] = round(
            _measure_inference_seconds(bundle["model"], val_split_df[features]), 4
        )

    best_bundle = joblib.load(best_model_path)
    feature_names = list(best_bundle["features"])

    # Enrich comparison dataframe with ranks, sizes, and inference latency
    enriched_df = comparison_df.copy()
    enriched_df["display_name"] = enriched_df["model"].map(display_name)
    enriched_df["model_family"] = enriched_df["model"].map(MODEL_FAMILIES)
    enriched_df["is_selected"] = enriched_df["model"] == selected_model
    enriched_df["rank_val_rmspe"] = enriched_df["rmspe"].rank(method="min", ascending=True).astype(int)
    enriched_df["rank_val_rmse"] = enriched_df["rmse"].rank(method="min", ascending=True).astype(int)
    enriched_df["rank_val_mae"] = enriched_df["mae"].rank(method="min", ascending=True).astype(int)
    enriched_df["rank_val_r2"] = enriched_df["r2"].rank(method="min", ascending=False).astype(int)
    enriched_df["artifact_size_mb"] = enriched_df["model"].map(artifact_sizes_mb)
    enriched_df["val_inference_seconds"] = enriched_df["model"].map(inference_seconds)
    if training_durations:
        enriched_df["training_time_seconds"] = enriched_df["model"].map(training_durations)

    # Error analysis tables for selected model (also available on disk)
    err_sales_level_df = pd.read_csv(report_dir / "error_analysis_by_sales_level.csv")
    err_month_df = pd.read_csv(report_dir / "error_analysis_by_month.csv")

    # Generate presentation charts into img_presen_ml/
    chart_paths = generate_presentation_charts(
        comparison_df=enriched_df,
        cv_results_df=cv_df,
        val_predictions_df=val_preds_df,
        selected_model=selected_model,
        selected_estimator=bundles[selected_model]["model"],
        feature_names=feature_names,
        error_by_sales_level_df=err_sales_level_df,
        error_by_month_df=err_month_df,
        output_dir=pres_dir,
        dpi=chart_dpi,
    )

    resolved_uri = resolve_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    artifact_root = (
        root_dir / "mlruns"
        if resolved_uri == f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
        else None
    )
    experiment_id = _ensure_experiment(client, experiment_name, artifact_root=artifact_root)
    if reset_existing_runs:
        _clean_existing_project_runs(client, experiment_id)
    mlflow.set_experiment(experiment_name)

    # Signature & input example from actual 61 numeric predictor features
    input_example = val_split_df[feature_names].head(5).copy()
    sig_sample = val_split_df[feature_names].head(50)
    pip_reqs = _build_pip_requirements()

    logged_runs: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_root = Path(tmp_str)

        # Log one structured run for each of the 7 models
        for idx, row in enriched_df.iterrows():
            m_key = str(row["model"])
            rank_num = int(row["rank_val_rmspe"])
            run_name = f"{rank_num:02d}-{m_key}"
            print(f"Logging MLflow run: {run_name}...", flush=True)
            bundle = bundles[m_key]
            estimator = bundle["model"]
            pred_col = f"Predicted_{m_key}"
            is_sel = m_key == selected_model

            # Per-model CV folds for best candidate
            best_cv_folds = cv_df[
                (cv_df["model"] == m_key) & (cv_df["parameters"] == row["parameters"])
            ].sort_values("fold")
            all_model_cv = cv_df[cv_df["model"] == m_key]

            with mlflow.start_run(run_name=run_name) as run:
                logged_runs[m_key] = run.info.run_id
                mlflow.set_tags({
                    "project": "rossmann-store-sales-forecasting",
                    "run_type": "model_evaluation",
                    "model_name": m_key,
                    "display_name": str(row["display_name"]),
                    "model_family": str(row["model_family"]),
                    "is_selected_model": str(is_sel).lower(),
                    "rank_val_rmspe": str(rank_num),
                    "selection_criterion": "lowest_val_rmspe_tiebreak_val_rmse",
                })

                params: dict[str, Any] = {
                    "model_name": m_key,
                    "display_name": str(row["display_name"]),
                    "algorithm_class": type(estimator).__name__,
                    "model_family": str(row["model_family"]),
                    "tuned_parameters": str(row["parameters"]),
                    "feature_count": int(eval_meta["feature_count"]),
                    "feature_groups": "4 daily inputs, 20 calendar/cyclical, 28 store/comp/Promo2/holiday, 9 causal sales history",
                    "training_rows": int(eval_meta["training_rows"]),
                    "validation_rows": int(eval_meta["validation_rows"]),
                    "validation_nonzero_sales_rows": int(eval_meta["validation_rows"]) - int(eval_meta["zero_sales_rows_excluded_from_rmspe"]),
                    "validation_zero_sales_rows": int(eval_meta["zero_sales_rows_excluded_from_rmspe"]),
                    "validation_start": str(eval_meta["validation_start"]),
                    "validation_end": str(eval_meta["validation_end"]),
                    "forecast_horizon_days": int(eval_meta["cv_test_size_days"]),
                    "min_causal_lag_days": 49,
                    "cv_strategy": "TimeSeriesSplit_grouped_by_date",
                    "cv_splits": int(eval_meta["cv_splits"]),
                    "cv_test_size_days": int(eval_meta["cv_test_size_days"]),
                    "random_state": 42,
                    "negative_prediction_clipping": True,
                    "test_set_labeled": False,
                    "training_duration_recorded": bool(training_durations and m_key in training_durations),
                }
                params.update(_sanitize_estimator_params(estimator))
                mlflow.log_params(params)

                # Metrics (validation holdout + CV + operational footprint)
                residuals = val_preds_df[pred_col].to_numpy(dtype=float) - val_preds_df["Sales"].to_numpy(dtype=float)
                metrics: dict[str, float] = {
                    "val_rmspe": float(row["rmspe"]),
                    "val_rmse": float(row["rmse"]),
                    "val_mae": float(row["mae"]),
                    "val_r2": float(row["r2"]),
                    "val_mean_residual": float(np.mean(residuals)),
                    "val_median_abs_error": float(np.median(np.abs(residuals))),
                    "cv_mean_rmspe": float(row["cv_mean_rmspe"]),
                    "cv_std_rmspe": float(best_cv_folds["rmspe"].std(ddof=1)) if len(best_cv_folds) > 1 else 0.0,
                    "cv_mean_rmse": float(row["cv_mean_rmse"]),
                    "cv_mean_mae": float(row["cv_mean_mae"]),
                    "cv_mean_r2": float(best_cv_folds["r2"].mean()) if len(best_cv_folds) else float("nan"),
                    "rank_val_rmspe": float(row["rank_val_rmspe"]),
                    "rank_val_rmse": float(row["rank_val_rmse"]),
                    "rank_val_mae": float(row["rank_val_mae"]),
                    "rank_val_r2": float(row["rank_val_r2"]),
                    "artifact_size_mb": float(row["artifact_size_mb"]),
                    "val_inference_seconds": float(row["val_inference_seconds"]),
                }
                for cv_row in best_cv_folds.itertuples():
                    fnum = int(cv_row.fold)
                    metrics[f"cv_fold_{fnum}_rmspe"] = float(cv_row.rmspe)
                    metrics[f"cv_fold_{fnum}_rmse"] = float(cv_row.rmse)
                    metrics[f"cv_fold_{fnum}_mae"] = float(cv_row.mae)
                    metrics[f"cv_fold_{fnum}_r2"] = float(cv_row.r2)
                if training_durations and m_key in training_durations:
                    metrics["training_time_seconds"] = float(training_durations[m_key])

                mlflow.log_metrics({k: v for k, v in metrics.items() if np.isfinite(v)})

                # Per-model artifact files
                model_art_dir = tmp_root / m_key
                model_art_dir.mkdir(parents=True, exist_ok=True)

                config_payload = {
                    "model_name": m_key,
                    "display_name": str(row["display_name"]),
                    "algorithm_class": type(estimator).__name__,
                    "tuned_parameters": json.loads(str(row["parameters"])),
                    "estimator_params": {
                        k: v for k, v in estimator.get_params(deep=False).items()
                        if isinstance(v, (str, int, float, bool)) or v is None
                    },
                    "features": feature_names,
                    "fit_period_end": bundle.get("fit_period_end"),
                    "is_selected": is_sel,
                }
                (model_art_dir / "model_config.json").write_text(
                    json.dumps(config_payload, indent=2), encoding="utf-8"
                )
                (model_art_dir / "evaluation_summary.json").write_text(
                    json.dumps({"metrics": metrics, "selected": is_sel}, indent=2), encoding="utf-8"
                )
                all_model_cv.to_csv(model_art_dir / "cv_folds.csv", index=False)

                store_err, month_err, sales_lvl_err = _compute_error_tables(val_preds_df, pred_col)
                store_err.to_csv(model_art_dir / "error_by_store.csv", index=False)
                month_err.to_csv(model_art_dir / "error_by_month.csv", index=False)
                sales_lvl_err.to_csv(model_art_dir / "error_by_sales_level.csv", index=False)

                fi_df = _extract_feature_importance_table(estimator, feature_names)
                if fi_df is not None:
                    fi_df.to_csv(model_art_dir / "feature_importance.csv", index=False)

                # Sample of predictions (full validation predictions logged on comparison & selected run)
                sample_preds = val_preds_df[["Store", "Date", "Sales", pred_col]].head(1000).copy()
                sample_preds = sample_preds.rename(columns={pred_col: "PredictedSales"})
                sample_preds["Residual"] = sample_preds["PredictedSales"] - sample_preds["Sales"]
                sample_preds.to_csv(model_art_dir / "validation_predictions_sample.csv", index=False)

                mlflow.log_artifact(str(model_art_dir / "model_config.json"), artifact_path="config")
                for fname in (
                    "evaluation_summary.json",
                    "cv_folds.csv",
                    "error_by_store.csv",
                    "error_by_month.csv",
                    "error_by_sales_level.csv",
                    "validation_predictions_sample.csv",
                ):
                    mlflow.log_artifact(str(model_art_dir / fname), artifact_path="evaluation")
                if fi_df is not None:
                    mlflow.log_artifact(str(model_art_dir / "feature_importance.csv"), artifact_path="evaluation")

                # Per-model diagnostic plots
                plots_dir = model_art_dir / "plots"
                plot_files = generate_per_model_artifacts(
                    model_key=m_key,
                    estimator=estimator,
                    feature_names=feature_names,
                    val_df=val_preds_df,
                    pred_col=pred_col,
                    output_dir=plots_dir,
                    dpi=200,
                )
                for pf in plot_files:
                    mlflow.log_artifact(str(pf), artifact_path="plots")

                # Log the trained sklearn-compatible validation model with signature & input example
                if log_models:
                    sig = infer_signature(sig_sample, np.maximum(estimator.predict(sig_sample), 0))
                    mlflow.sklearn.log_model(
                        sk_model=estimator,
                        name="validation_model",
                        signature=sig,
                        input_example=input_example,
                        pip_requirements=pip_reqs,
                        serialization_format="cloudpickle",
                    )

                # For the selected model, also log full validation predictions, full-data final model, and test forecast summary
                if is_sel:
                    mlflow.log_artifact(str(val_preds_path), artifact_path="predictions")
                    test_pred_path = pred_dir / "test_predictions.csv"
                    if test_pred_path.exists():
                        test_df = pd.read_csv(test_pred_path)
                        test_summary = {
                            "rows": int(len(test_df)),
                            "predicted_sales_mean": float(test_df["Sales"].mean()),
                            "predicted_sales_median": float(test_df["Sales"].median()),
                            "predicted_sales_min": float(test_df["Sales"].min()),
                            "predicted_sales_max": float(test_df["Sales"].max()),
                            "zero_sales_predictions": int((test_df["Sales"] == 0).sum()),
                            "note": "Kaggle test set has no ground-truth Sales labels; no test accuracy metrics exist.",
                        }
                        (model_art_dir / "test_predictions_summary.json").write_text(
                            json.dumps(test_summary, indent=2), encoding="utf-8"
                        )
                        mlflow.log_artifact(str(model_art_dir / "test_predictions_summary.json"), artifact_path="predictions")
                        mlflow.log_artifact(str(test_pred_path), artifact_path="predictions")

                    if log_models:
                        final_est = best_bundle["model"]
                        final_sig = infer_signature(sig_sample, np.maximum(final_est.predict(sig_sample), 0))
                        mlflow.sklearn.log_model(
                            sk_model=final_est,
                            name="final_model",
                            signature=final_sig,
                            input_example=input_example,
                            pip_requirements=pip_reqs,
                            serialization_format="cloudpickle",
                        )

        # Consolidated comparison run across all 7 models
        print("Logging MLflow run: 00-model-comparison-summary...", flush=True)
        with mlflow.start_run(run_name="00-model-comparison-summary") as comp_run:
            logged_runs["comparison_summary"] = comp_run.info.run_id
            mlflow.set_tags({
                "project": "rossmann-store-sales-forecasting",
                "run_type": "model_comparison",
                "selected_model": selected_model,
                "selected_display_name": display_name(selected_model),
                "total_models_compared": str(len(enriched_df)),
                "selection_criterion": "lowest_val_rmspe_tiebreak_val_rmse",
            })
            mlflow.log_params({
                "selected_model": selected_model,
                "selected_display_name": display_name(selected_model),
                "selected_parameters": json.dumps(selected_params, sort_keys=True),
                "selection_criterion": "Lowest holdout validation RMSPE (non-zero sales); tie-breaker RMSE",
                "models_compared": ", ".join(enriched_df["model"].tolist()),
                "feature_count": int(eval_meta["feature_count"]),
                "training_rows": int(eval_meta["training_rows"]),
                "validation_rows": int(eval_meta["validation_rows"]),
                "validation_start": str(eval_meta["validation_start"]),
                "validation_end": str(eval_meta["validation_end"]),
                "cv_splits": int(eval_meta["cv_splits"]),
                "cv_test_size_days": int(eval_meta["cv_test_size_days"]),
                "test_set_labeled": False,
            })

            best_row = enriched_df.iloc[0]
            second_row = enriched_df.iloc[1]
            dummy_row = enriched_df[enriched_df["model"] == "dummy_baseline"].iloc[0]
            rmspe_reduction = (
                (float(dummy_row["rmspe"]) - float(best_row["rmspe"])) / float(dummy_row["rmspe"])
            ) * 100.0
            mlflow.log_metrics({
                "models_compared_count": float(len(enriched_df)),
                "best_val_rmspe": float(best_row["rmspe"]),
                "best_val_rmse": float(best_row["rmse"]),
                "best_val_mae": float(best_row["mae"]),
                "best_val_r2": float(best_row["r2"]),
                "second_best_val_rmspe": float(second_row["rmspe"]),
                "rmspe_margin_vs_runner_up": float(second_row["rmspe"] - best_row["rmspe"]),
                "dummy_val_rmspe": float(dummy_row["rmspe"]),
                "rmspe_relative_reduction_vs_dummy_pct": float(rmspe_reduction),
            })

            comp_art_dir = tmp_root / "comparison"
            comp_art_dir.mkdir(parents=True, exist_ok=True)
            enriched_path = comp_art_dir / "model_comparison_full.csv"
            enriched_df.to_csv(enriched_path, index=False)
            mlflow.log_artifact(str(enriched_path), artifact_path="tables")

            for tbl_path in (
                comparison_path,
                cv_path,
                report_dir / "error_analysis_by_store.csv",
                report_dir / "error_analysis_by_month.csv",
                report_dir / "error_analysis_by_sales_level.csv",
            ):
                if tbl_path.exists():
                    mlflow.log_artifact(str(tbl_path), artifact_path="tables")

            for rep_path in (
                eval_metrics_path,
                report_dir / "model_training_evaluation_report.md",
                root_dir / "MODEL_COMPARISON_REPORT.md",
                pres_dir / "ML_Model_Comparison_Report.md",
            ):
                if rep_path.exists():
                    mlflow.log_artifact(str(rep_path), artifact_path="reports")

            for chart_path in chart_paths.values():
                mlflow.log_artifact(str(chart_path), artifact_path="charts")

            mlflow.log_artifact(str(val_preds_path), artifact_path="predictions")

    return {
        "tracking_uri": resolved_uri,
        "experiment_name": experiment_name,
        "experiment_id": experiment_id,
        "selected_model": selected_model,
        "runs": logged_runs,
        "charts": {k: str(v) for k, v in chart_paths.items()},
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or rebuild the Rossmann MLflow experiment from saved model artifacts."
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI env var or sqlite:///mlflow.db).",
    )
    parser.add_argument(
        "--experiment-name",
        default=DEFAULT_EXPERIMENT_NAME,
        help="Target MLflow experiment name.",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Keep previous active runs instead of replacing them (not recommended).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = log_rossmann_mlflow_experiment(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        reset_existing_runs=not args.keep_existing,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
