"""High-resolution presentation and MLflow diagnostic charts for Rossmann forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISPLAY_NAMES: dict[str, str] = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
    "ridge_regression": "Ridge Regression",
    "linear_regression": "Linear Regression",
    "dummy_baseline": "Dummy Baseline",
}

MODEL_FAMILIES: dict[str, str] = {
    "lightgbm": "Gradient Boosted Trees",
    "xgboost": "Gradient Boosted Trees",
    "random_forest": "Bagged Decision Trees",
    "hist_gradient_boosting": "Gradient Boosted Trees",
    "ridge_regression": "Regularized Linear",
    "linear_regression": "Linear Regression",
    "dummy_baseline": "Naive Baseline",
}

FEATURE_GROUPS: dict[str, str] = {
    "DayOfWeek": "Daily Inputs",
    "Open": "Daily Inputs",
    "Promo": "Daily Inputs",
    "SchoolHoliday": "Daily Inputs",
    "sales_lag_49d": "Causal Sales History",
    "sales_lag_49d_missing": "Causal Sales History",
    "sales_lag_56d": "Causal Sales History",
    "sales_lag_56d_missing": "Causal Sales History",
    "sales_lag_70d": "Causal Sales History",
    "sales_lag_70d_missing": "Causal Sales History",
    "sales_rolling_28d_mean": "Causal Sales History",
    "sales_rolling_28d_std": "Causal Sales History",
    "sales_rolling_28d_count": "Causal Sales History",
}

SELECTED_COLOR = "#0F766E"   # Deep teal accent for selected model
RUNNER_UP_COLOR = "#2563EB"  # Royal blue for strong contenders
NEUTRAL_COLOR = "#64748B"    # Slate gray for other models
BASELINE_COLOR = "#DC2626"   # Red accent for dummy baseline / reference lines
WARN_COLOR = "#D97706"       # Amber accent

GROUP_COLORS: dict[str, str] = {
    "Causal Sales History": "#0F766E",
    "Calendar": "#2563EB",
    "Store / Promo2 / Competition": "#7C3AED",
    "Daily Inputs": "#D97706",
}


def display_name(model_key: str) -> str:
    """Return a clean human-readable display name for a model key."""
    return DISPLAY_NAMES.get(model_key, model_key.replace("_", " ").title())


def classify_feature_group(feature_name: str) -> str:
    """Classify one of the 61 Rossmann predictors into its feature group."""
    if feature_name in FEATURE_GROUPS:
        return FEATURE_GROUPS[feature_name]
    calendar_prefixes = (
        "year", "month", "day_of_", "week_of_year", "quarter",
        "days_to_month_end", "is_weekend", "is_sunday",
        "is_month_", "is_mid_month_", "dow_", "month_", "dom_", "doy_",
    )
    if feature_name.startswith(calendar_prefixes):
        return "Calendar"
    return "Store / Promo2 / Competition"


def _apply_clean_style() -> None:
    """Apply consistent publication-grade matplotlib styling."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
    })


def _model_colors(models: list[str], selected_model: str) -> list[str]:
    colors = []
    for m in models:
        if m == selected_model:
            colors.append(SELECTED_COLOR)
        elif m == "dummy_baseline":
            colors.append(BASELINE_COLOR)
        elif m in {"xgboost", "random_forest", "hist_gradient_boosting"}:
            colors.append(RUNNER_UP_COLOR)
        else:
            colors.append(NEUTRAL_COLOR)
    return colors


def _save_fig(fig: plt.Figure, output_path: Path, dpi: int = 300) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def generate_presentation_charts(
    comparison_df: pd.DataFrame,
    cv_results_df: pd.DataFrame,
    val_predictions_df: pd.DataFrame,
    selected_model: str,
    selected_estimator: Any,
    feature_names: list[str],
    error_by_sales_level_df: pd.DataFrame,
    error_by_month_df: pd.DataFrame,
    output_dir: Path,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate all high-resolution presentation charts in ``output_dir``."""
    _apply_clean_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = comparison_df.sort_values(["rmspe", "rmse"], ascending=[True, True]).reset_index(drop=True)
    df["display_name"] = df["model"].map(display_name)
    labels = df["display_name"].tolist()
    models = df["model"].tolist()
    colors = _model_colors(models, selected_model)
    sel_label = display_name(selected_model)

    generated: dict[str, Path] = {}

    # 1. Overall 4-panel dashboard (separate scales per panel)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Rossmann Store Sales Forecasting — 7-Model Holdout Validation Dashboard\n"
        "(Chronological Holdout: 2015-06-14 to 2015-07-31 | 48 Days | 53,520 Rows)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    panels = [
        (axes[0, 0], df["rmspe"] * 100.0, "Validation RMSPE (%) — Lower is Better", "RMSPE (%)", "{:.2f}%"),
        (axes[0, 1], df["rmse"], "Validation RMSE (Sales Units) — Lower is Better", "RMSE (Sales)", "{:,.1f}"),
        (axes[1, 0], df["mae"], "Validation MAE (Sales Units) — Lower is Better", "MAE (Sales)", "{:,.1f}"),
        (axes[1, 1], df["r2"], "Validation R² Score — Higher is Better", "R²", "{:.4f}"),
    ]
    y_pos = np.arange(len(labels))
    for ax, values, title, xlabel, fmt in panels:
        bars = ax.barh(y_pos, values, color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.65)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)
        vmax = float(np.max(values))
        vmin = float(np.min(values))
        pad = max((vmax - vmin) * 0.18, 0.05)
        if vmin < 0:
            ax.axvline(0, color="#334155", linewidth=0.9)
            ax.set_xlim(min(-0.25, vmin - pad * 1.1), vmax + pad)
        else:
            ax.set_xlim(0.0, vmax + pad)
        for bar, val in zip(bars, values):
            offset = (vmax - min(0.0, vmin)) * 0.018
            xpos = val + offset if val >= 0 else val - offset
            ha = "left" if val >= 0 else "right"
            ax.text(xpos, bar.get_y() + bar.get_height() / 2, fmt.format(val),
                    va="center", ha=ha, fontsize=8.8, fontweight="bold", color="#0F172A")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    generated["overall_comparison"] = _save_fig(fig, output_dir / "01_overall_model_comparison.png", dpi)

    # 2. Dedicated RMSPE comparison (primary selection metric)
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    rmspe_pct = df["rmspe"] * 100.0
    bars = ax.barh(y_pos, rmspe_pct, color=colors, edgecolor="#1E293B", linewidth=0.6, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{lbl}  [SELECTED]" if m == selected_model else lbl for m, lbl in zip(models, labels)],
        fontweight="bold",
    )
    ax.invert_yaxis()
    ax.set_xlabel("Validation RMSPE (%) — Non-zero sales rows (n = 45,884)")
    ax.set_title(
        "Model Selection Criterion: Holdout Validation RMSPE Across All 7 Models\n"
        f"{sel_label} achieves the lowest RMSPE (14.33%), a 67.8% relative error reduction vs. Dummy Baseline",
        pad=12,
    )
    ax.set_xlim(0, float(rmspe_pct.max()) * 1.16)
    ax.axvline(float(rmspe_pct.iloc[0]), color=SELECTED_COLOR, linestyle=":", linewidth=1.3, alpha=0.8)
    for bar, val, m in zip(bars, rmspe_pct, models):
        suffix = "  (Best)" if m == selected_model else ""
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%{suffix}",
                va="center", ha="left", fontsize=9.8,
                fontweight="bold" if m == selected_model else "normal", color="#0F172A")
    fig.tight_layout()
    generated["rmspe_comparison"] = _save_fig(fig, output_dir / "02_rmspe_comparison.png", dpi)

    # 3. RMSE and MAE comparison (two clean side-by-side panels)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0), sharey=True)
    fig.suptitle(
        "Validation Error Magnitude Comparison: RMSE vs. MAE (Sales Units)\n"
        "Chronological 48-Day Holdout (Lower is Better)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    for idx_ax, (ax, col, title, xlabel) in enumerate([
        (ax1, "rmse", "Root Mean Squared Error (RMSE)", "RMSE (Daily Sales Units)"),
        (ax2, "mae", "Mean Absolute Error (MAE)", "MAE (Daily Sales Units)"),
    ]):
        vals = df[col]
        bars = ax.barh(y_pos, vals, color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.62)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        if idx_ax == 0:
            ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, float(vals.max()) * 1.18)
        for bar, val in zip(bars, vals):
            ax.text(val + float(vals.max()) * 0.015, bar.get_y() + bar.get_height() / 2,
                    f"{val:,.2f}", va="center", ha="left", fontsize=9.2, color="#0F172A")
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    generated["rmse_mae_comparison"] = _save_fig(fig, output_dir / "03_rmse_mae_comparison.png", dpi)

    # 4. R2 comparison
    fig, ax = plt.subplots(figsize=(11, 5.8))
    bars = ax.barh(y_pos, df["r2"], color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_xlim(-0.14, 1.08)
    ax.set_xlabel("Coefficient of Determination (R²) — Higher is Better")
    ax.set_title(
        "Explained Variance (Validation R²) Across All 7 Models\n"
        "Tree ensembles explain ~94% of holdout sales variance vs. ~87% for linear models",
        pad=12,
    )
    for bar, val in zip(bars, df["r2"]):
        xpos = val + 0.015 if val >= 0 else val - 0.015
        ha = "left" if val >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                va="center", ha=ha, fontsize=9.5, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    generated["r2_comparison"] = _save_fig(fig, output_dir / "04_r2_comparison.png", dpi)

    # 5. Multi-metric model ranking matrix
    rank_df = pd.DataFrame({
        "Holdout RMSPE": df["rmspe"].rank(method="min", ascending=True).astype(int).to_numpy(),
        "Holdout MAE": df["mae"].rank(method="min", ascending=True).astype(int).to_numpy(),
        "Holdout RMSE": df["rmse"].rank(method="min", ascending=True).astype(int).to_numpy(),
        "Holdout R²": df["r2"].rank(method="min", ascending=False).astype(int).to_numpy(),
        "CV Mean RMSPE": df["cv_mean_rmspe"].rank(method="min", ascending=True).astype(int).to_numpy(),
    }, index=labels)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    im = ax.imshow(rank_df.to_numpy(), cmap="YlGnBu_r", aspect="auto", vmin=1, vmax=7)
    ax.set_xticks(np.arange(rank_df.shape[1]))
    ax.set_xticklabels(rank_df.columns, fontweight="bold")
    ax.set_yticks(np.arange(rank_df.shape[0]))
    ax.set_yticklabels(
        [f"{lbl} ★" if m == selected_model else lbl for m, lbl in zip(models, labels)],
        fontweight="bold",
    )
    ax.grid(False)
    for i in range(rank_df.shape[0]):
        for j in range(rank_df.shape[1]):
            r = int(rank_df.iloc[i, j])
            text_color = "white" if r <= 2 else "#0F172A"
            ax.text(j, i, f"#{r}", ha="center", va="center",
                    fontsize=11, fontweight="bold" if r == 1 else "normal", color=text_color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Model Rank (1 = Best, 7 = Worst)")
    ax.set_title(
        "Model Ranking Matrix Across All Validation & Cross-Validation Metrics\n"
        f"★ {sel_label} ranks #1 on Holdout RMSPE (primary metric) and #1 on Holdout MAE; #2 on RMSE/R²",
        pad=12,
    )
    fig.tight_layout()
    generated["model_ranking"] = _save_fig(fig, output_dir / "05_model_ranking.png", dpi)

    # 6. CV vs Holdout RMSPE + Fold trajectory
    cv_best_rows = []
    for row in df.itertuples():
        sub = cv_results_df[
            (cv_results_df["model"] == row.model)
            & (cv_results_df["parameters"] == row.parameters)
        ].sort_values("fold")
        cv_best_rows.append({
            "model": row.model,
            "label": display_name(row.model),
            "cv_mean": float(sub["rmspe"].mean()) * 100.0,
            "cv_std": float(sub["rmspe"].std(ddof=1)) * 100.0 if len(sub) > 1 else 0.0,
            "holdout": float(row.rmspe) * 100.0,
            "fold_1": float(sub.iloc[0]["rmspe"]) * 100.0,
            "fold_2": float(sub.iloc[1]["rmspe"]) * 100.0,
            "fold_3": float(sub.iloc[2]["rmspe"]) * 100.0,
        })
    cv_summary = pd.DataFrame(cv_best_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.suptitle(
        "Chronological Cross-Validation (3 Expanding Folds) vs. Final 48-Day Holdout RMSPE",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    x = np.arange(len(cv_summary))
    w = 0.36
    b1 = ax1.bar(x - w / 2, cv_summary["cv_mean"], yerr=cv_summary["cv_std"],
                 width=w, capsize=4, label="3-Fold CV Mean ± SD", color="#94A3B8", edgecolor="#1E293B", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, cv_summary["holdout"], width=w,
                 label="Final 48-Day Holdout", color=SELECTED_COLOR, edgecolor="#1E293B", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cv_summary["label"], rotation=25, ha="right")
    ax1.set_ylabel("RMSPE (%)")
    ax1.set_title("CV Mean RMSPE vs. Holdout RMSPE (All 7 Models)")
    ax1.legend()
    for bar, val in zip(b2, cv_summary["holdout"]):
        ax1.text(bar.get_x() + bar.get_width() * 0.72, val + 0.9, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Right panel: Fold-by-fold trajectory for top 4 tree models
    top4 = cv_summary[cv_summary["model"].isin(["lightgbm", "xgboost", "random_forest", "hist_gradient_boosting"])]
    periods = ["CV Fold 1\n(Jan–Mar 15)", "CV Fold 2\n(Mar–Apr 15)", "CV Fold 3\n(Apr–Jun 15)", "Holdout\n(Jun–Jul 15)"]
    line_styles = {
        "lightgbm": (SELECTED_COLOR, "-", "o", 2.6),
        "xgboost": (RUNNER_UP_COLOR, "--", "s", 2.1),
        "random_forest": ("#7C3AED", "-.", "^", 1.9),
        "hist_gradient_boosting": (WARN_COLOR, ":", "D", 1.9),
    }
    for row in top4.itertuples():
        c, ls, mk, lw = line_styles[row.model]
        ax2.plot(
            periods,
            [row.fold_1, row.fold_2, row.fold_3, row.holdout],
            color=c, linestyle=ls, marker=mk, linewidth=lw, markersize=7, label=row.label,
        )
    ax2.set_ylabel("RMSPE (%)")
    ax2.set_title("Expanding-Window Error Trajectory (Top 4 Tree Models)")
    ax2.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    generated["cv_vs_holdout"] = _save_fig(fig, output_dir / "06_cv_vs_holdout_rmspe.png", dpi)

    # 7. Efficiency: Artifact size & Validation inference time (only if columns are present)
    if "artifact_size_mb" in df.columns and "val_inference_seconds" in df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
        fig.suptitle(
            "Model Deployment Footprint: Serialized Artifact Size & Holdout Inference Latency\n"
            "(Measured directly on saved validation artifacts over 53,520 holdout rows)",
            fontsize=13, fontweight="bold", y=0.98,
        )
        bars1 = ax1.barh(y_pos, df["artifact_size_mb"], color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.6)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels)
        ax1.invert_yaxis()
        ax1.set_xscale("log")
        ax1.set_xlabel("Serialized Artifact Size (MB, log scale)")
        ax1.set_title("Model Storage Footprint (Random Forest = 352.0 MB vs. LightGBM = 1.14 MB)")
        ax1.set_xlim(1e-3, float(df["artifact_size_mb"].max()) * 4.5)
        for bar, val in zip(bars1, df["artifact_size_mb"]):
            lbl_txt = f"{val:.2f} MB" if val >= 0.1 else f"{val * 1024:.1f} KB"
            ax1.text(val * 1.18, bar.get_y() + bar.get_height() / 2, lbl_txt,
                     va="center", ha="left", fontsize=9.0, color="#0F172A")

        bars2 = ax2.barh(y_pos, df["val_inference_seconds"], color=colors, edgecolor="#1E293B", linewidth=0.5, height=0.6)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(labels)
        ax2.invert_yaxis()
        ax2.set_xlabel("Holdout Inference Time (seconds for 53,520 rows)")
        ax2.set_title("Batch Scoring Latency on 48-Day Holdout")
        ax2.set_xlim(0, float(df["val_inference_seconds"].max()) * 1.22)
        for bar, val in zip(bars2, df["val_inference_seconds"]):
            ax2.text(val + float(df["val_inference_seconds"].max()) * 0.015,
                     bar.get_y() + bar.get_height() / 2, f"{val:.3f}s",
                     va="center", ha="left", fontsize=9.0, color="#0F172A")

        fig.tight_layout(rect=[0, 0, 1, 0.90])
        generated["efficiency_tradeoff"] = _save_fig(fig, output_dir / "07_efficiency_size_and_latency.png", dpi)

    # 8. Selected Model: Actual vs Predicted (time series + scatter)
    daily = (
        val_predictions_df.groupby("Date", as_index=False)
        .agg(Actual=("Sales", "mean"), Predicted=("PredictedSales", "mean"))
        .sort_values("Date")
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.suptitle(
        f"Selected Model ({sel_label}) — Actual vs. Predicted Sales on 48-Day Chronological Holdout",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    ax1.plot(daily["Date"], daily["Actual"], color="#0F172A", linewidth=2.0, marker="o", markersize=3.5, label="Actual Mean Daily Sales")
    ax1.plot(daily["Date"], daily["Predicted"], color=SELECTED_COLOR, linewidth=2.0, linestyle="--", marker="x", markersize=4, label=f"{sel_label} Predicted")
    ax1.set_title("Daily Mean Sales Across 1,115 Stores (2015-06-14 to 2015-07-31)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Mean Sales per Store")
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend()

    sample = val_predictions_df.sample(min(len(val_predictions_df), 12000), random_state=42)
    ax2.scatter(sample["Sales"], sample["PredictedSales"], s=8, alpha=0.22, color=SELECTED_COLOR, edgecolors="none")
    max_val = float(max(sample["Sales"].max(), sample["PredictedSales"].max())) * 1.03
    ax2.plot([0, max_val], [0, max_val], color=BASELINE_COLOR, linestyle="--", linewidth=1.4, label="Ideal (y = x)")
    sel_row = df[df["model"] == selected_model].iloc[0]
    ax2.set_xlim(0, max_val)
    ax2.set_ylim(0, max_val)
    ax2.set_title(f"Row-Level Actual vs. Predicted (R² = {sel_row['r2']:.4f}, RMSPE = {sel_row['rmspe']*100:.2f}%)")
    ax2.set_xlabel("Actual Sales")
    ax2.set_ylabel("Predicted Sales")
    ax2.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    generated["selected_actual_vs_predicted"] = _save_fig(fig, output_dir / "08_selected_actual_vs_predicted.png", dpi)

    # 9. Selected Model: Residual Analysis
    residuals = val_predictions_df["Residual"].to_numpy(dtype=float)
    pred_vals = val_predictions_df["PredictedSales"].to_numpy(dtype=float)
    mean_res = float(np.mean(residuals))
    med_res = float(np.median(residuals))
    std_res = float(np.std(residuals))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle(
        f"Selected Model ({sel_label}) — Holdout Residual Diagnostics (Residual = Predicted - Actual)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    clipped_res = np.clip(residuals, -5000, 5000)
    ax1.hist(clipped_res, bins=80, color=SELECTED_COLOR, alpha=0.82, edgecolor="white", linewidth=0.3)
    ax1.axvline(0, color="#0F172A", linewidth=1.3, label="Zero Error")
    ax1.axvline(mean_res, color=BASELINE_COLOR, linestyle="--", linewidth=1.3, label=f"Mean = {mean_res:+.1f}")
    ax1.axvline(med_res, color=WARN_COLOR, linestyle=":", linewidth=1.5, label=f"Median = {med_res:+.1f}")
    ax1.set_title("Residual Distribution (clipped to [-5,000, +5,000] for readability)")
    ax1.set_xlabel("Residual (Predicted - Actual Sales)")
    ax1.set_ylabel("Holdout Row Count")
    ax1.legend()

    sample_idx = np.random.default_rng(42).choice(len(residuals), size=min(len(residuals), 12000), replace=False)
    ax2.scatter(pred_vals[sample_idx], residuals[sample_idx], s=8, alpha=0.22, color=RUNNER_UP_COLOR, edgecolors="none")
    ax2.axhline(0, color="#0F172A", linewidth=1.2)
    ax2.axhline(2 * std_res, color=BASELINE_COLOR, linestyle="--", linewidth=1.0, alpha=0.8, label=f"±2 SD (±{2*std_res:,.0f})")
    ax2.axhline(-2 * std_res, color=BASELINE_COLOR, linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_title("Residuals vs. Predicted Sales (Outlier & Variance Check)")
    ax2.set_xlabel("Predicted Sales")
    ax2.set_ylabel("Residual (Predicted - Actual)")
    ax2.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    generated["selected_residual_analysis"] = _save_fig(fig, output_dir / "09_selected_residual_analysis.png", dpi)

    # 10. Selected Model: Feature Importance (top 20)
    if hasattr(selected_estimator, "feature_importances_"):
        imp_df = (
            pd.DataFrame({
                "feature": feature_names,
                "importance": selected_estimator.feature_importances_,
            })
            .assign(group=lambda d: d["feature"].map(classify_feature_group))
            .nlargest(20, "importance")
            .sort_values("importance", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(11.5, 7.5))
        bar_colors = [GROUP_COLORS[g] for g in imp_df["group"]]
        bars = ax.barh(imp_df["feature"], imp_df["importance"], color=bar_colors, edgecolor="#1E293B", linewidth=0.45)
        ax.set_xlabel("Split Feature Importance (LightGBM)")
        ax.set_title(
            f"Top 20 Most Important Predictors — {sel_label} (Validation Fit, 61 Total Features)\n"
            "Color-coded by feature engineering group",
            pad=12,
        )
        ax.set_xlim(0, float(imp_df["importance"].max()) * 1.15)
        for bar, val in zip(bars, imp_df["importance"]):
            ax.text(val + float(imp_df["importance"].max()) * 0.012,
                    bar.get_y() + bar.get_height() / 2, f"{int(val):,}",
                    va="center", ha="left", fontsize=8.8, color="#0F172A")
        handles = [
            plt.Rectangle((0, 0), 1, 1, color=color, label=grp)
            for grp, color in GROUP_COLORS.items()
            if grp in set(imp_df["group"])
        ]
        ax.legend(handles=handles, title="Feature Group", loc="lower right")
        fig.tight_layout()
        generated["selected_feature_importance"] = _save_fig(fig, output_dir / "10_selected_feature_importance.png", dpi)

    # 11. Operational Error Breakdown by Sales Level & Month
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    fig.suptitle(
        f"Selected Model ({sel_label}) — Holdout Error Breakdown by Sales Volume & Month",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    sl_labels = error_by_sales_level_df["SalesLevel"].astype(str).tolist()
    sl_mae = error_by_sales_level_df["mae"].to_numpy(dtype=float)
    sl_rows = error_by_sales_level_df["rows"].to_numpy(dtype=int)
    bars1 = ax1.bar(sl_labels, sl_mae, color=RUNNER_UP_COLOR, edgecolor="#1E293B", linewidth=0.5)
    ax1.set_title("Validation MAE by Actual Sales Bucket")
    ax1.set_xlabel("Actual Daily Sales Level")
    ax1.set_ylabel("MAE (Sales Units)")
    ax1.tick_params(axis="x", rotation=25)
    ax1.set_ylim(0, float(sl_mae.max()) * 1.20)
    for bar, val, n in zip(bars1, sl_mae, sl_rows):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + float(sl_mae.max()) * 0.02,
                 f"{val:,.0f}\n(n={n:,})", ha="center", va="bottom", fontsize=8.0, color="#0F172A")

    months = error_by_month_df["Month"].astype(str).tolist()
    x_m = np.arange(len(months))
    w_m = 0.35
    ax2_twin = ax2.twinx()
    b_mae = ax2.bar(x_m - w_m / 2, error_by_month_df["mae"], width=w_m, color=SELECTED_COLOR,
                    edgecolor="#1E293B", linewidth=0.5, label="MAE (Sales)")
    b_rmspe = ax2_twin.bar(x_m + w_m / 2, error_by_month_df["rmspe"] * 100.0, width=w_m, color=WARN_COLOR,
                           edgecolor="#1E293B", linewidth=0.5, label="RMSPE (%)")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(months)
    ax2.set_title("Holdout Error by Calendar Month (2015-06 vs. 2015-07)")
    ax2.set_ylabel("MAE (Sales Units)", color=SELECTED_COLOR)
    ax2_twin.set_ylabel("RMSPE (%)", color=WARN_COLOR)
    ax2.set_ylim(0, float(error_by_month_df["mae"].max()) * 1.28)
    ax2_twin.set_ylim(0, float((error_by_month_df["rmspe"] * 100.0).max()) * 1.28)
    ax2_twin.grid(False)
    for bar, val in zip(b_mae, error_by_month_df["mae"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    for bar, val in zip(b_rmspe, error_by_month_df["rmspe"] * 100.0):
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.2f}%", ha="center", va="bottom", fontsize=9)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    generated["error_by_sales_and_month"] = _save_fig(fig, output_dir / "11_error_by_sales_level_and_month.png", dpi)

    return generated


def generate_per_model_artifacts(
    model_key: str,
    estimator: Any,
    feature_names: list[str],
    val_df: pd.DataFrame,
    pred_col: str,
    output_dir: Path,
    dpi: int = 200,
) -> list[Path]:
    """Generate diagnostic plots for an individual model run."""
    _apply_clean_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    title_name = display_name(model_key)

    actual = val_df["Sales"].to_numpy(dtype=float)
    predicted = val_df[pred_col].to_numpy(dtype=float)
    residuals = predicted - actual

    # 1. Actual vs Predicted daily average + sample scatter
    daily = (
        val_df.assign(Predicted=predicted)
        .groupby("Date", as_index=False)
        .agg(Actual=("Sales", "mean"), Predicted=("Predicted", "mean"))
        .sort_values("Date")
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(daily["Date"], daily["Actual"], color="#0F172A", linewidth=1.8, label="Actual Mean")
    ax1.plot(daily["Date"], daily["Predicted"], color=SELECTED_COLOR, linestyle="--", linewidth=1.8, label=f"{title_name}")
    ax1.set_title(f"{title_name}: Daily Mean Holdout Sales")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Mean Sales")
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend()

    sample_idx = np.random.default_rng(42).choice(len(actual), size=min(len(actual), 8000), replace=False)
    ax2.scatter(actual[sample_idx], predicted[sample_idx], s=8, alpha=0.22, color=RUNNER_UP_COLOR, edgecolors="none")
    mmax = float(max(actual[sample_idx].max(), predicted[sample_idx].max())) * 1.03
    ax2.plot([0, mmax], [0, mmax], color=BASELINE_COLOR, linestyle="--", linewidth=1.2)
    ax2.set_title(f"{title_name}: Actual vs. Predicted")
    ax2.set_xlabel("Actual Sales")
    ax2.set_ylabel("Predicted Sales")
    fig.tight_layout()
    saved.append(_save_fig(fig, output_dir / "actual_vs_predicted.png", dpi))

    # 2. Residual distribution
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.hist(np.clip(residuals, -6000, 6000), bins=70, color=RUNNER_UP_COLOR, alpha=0.82, edgecolor="white", linewidth=0.3)
    ax.axvline(0, color="#0F172A", linewidth=1.2, label="Zero Error")
    ax.axvline(float(np.mean(residuals)), color=BASELINE_COLOR, linestyle="--", linewidth=1.2,
               label=f"Mean = {np.mean(residuals):+.1f}")
    ax.set_title(f"{title_name}: Holdout Residual Distribution (Predicted - Actual)")
    ax.set_xlabel("Residual")
    ax.set_ylabel("Rows")
    ax.legend()
    fig.tight_layout()
    saved.append(_save_fig(fig, output_dir / "residual_distribution.png", dpi))

    # 3. Feature importance or standardized coefficient magnitude (if supported)
    importances = None
    imp_label = None
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        imp_label = "Feature Importance"
    elif hasattr(estimator, "named_steps"):
        for step in estimator.named_steps.values():
            if hasattr(step, "coef_"):
                importances = np.abs(np.asarray(step.coef_, dtype=float).ravel())
                imp_label = "|Standardized Coefficient|"
                break
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())
        imp_label = "|Coefficient|"

    if importances is not None and len(importances) == len(feature_names):
        top = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .nlargest(15, "importance")
            .sort_values("importance", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(9.5, 5.8))
        ax.barh(top["feature"], top["importance"], color=SELECTED_COLOR, edgecolor="#1E293B", linewidth=0.4)
        ax.set_title(f"{title_name}: Top 15 Predictors")
        ax.set_xlabel(imp_label)
        fig.tight_layout()
        saved.append(_save_fig(fig, output_dir / "feature_importance.png", dpi))

    return saved
