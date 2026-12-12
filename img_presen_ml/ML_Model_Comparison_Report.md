# ML Model Comparison & Presentation Visuals Guide

This guide documents all 11 high-resolution (`300 DPI`) presentation charts in `img_presen_ml/`, generated from the actual chronological validation and cross-validation outputs of the **Rossmann Store Sales Forecasting** project (`reports/model_comparison.csv`, `reports/cross_validation_results.csv`, `predictions/validation_predictions.parquet`, and the saved `.joblib` models in `models/`).

**Selected Model:** **LightGBM** (`num_leaves=63`) — chosen for achieving the lowest validation **RMSPE (14.33%)** on the untouched 48-day chronological holdout (`2015-06-14` to `2015-07-31`, 53,520 rows, 45,884 non-zero sales rows).

---

## Quick Reference Index

| Chart File | Primary Focus | Recommended Slide |
|---|---|---|
| `01_overall_model_comparison.png` | 4-metric holdout dashboard (RMSPE, RMSE, MAE, R²) | Executive Summary |
| `02_rmspe_comparison.png` | Primary selection metric (RMSPE %) across all 7 models | Model Selection |
| `03_rmse_mae_comparison.png` | Absolute & squared error magnitude (RMSE & MAE) | Error Magnitude |
| `04_r2_comparison.png` | Variance explained (R²) across model families | Model Fit |
| `05_model_ranking.png` | Multi-metric rank matrix (#1–#7 across 5 criteria) | Ranking & Trade-offs |
| `06_cv_vs_holdout_rmspe.png` | 3-fold expanding CV vs. final holdout trajectory | Temporal Robustness |
| `07_efficiency_size_and_latency.png` | Serialized artifact size (MB) & batch inference latency | Deployment Readiness |
| `08_selected_actual_vs_predicted.png` | LightGBM holdout daily trend & row-level scatter | Forecast Accuracy |
| `09_selected_residual_analysis.png` | LightGBM residual histogram & residual-vs-predicted check | Error Diagnostics |
| `10_selected_feature_importance.png` | Top 20 LightGBM predictors colored by feature group | Interpretability |
| `11_error_by_sales_level_and_month.png` | Error breakdown by sales volume bucket & calendar month | Operational Limitations |

---

## Detailed Chart Explanations & Presenter Talking Points

### 1. `01_overall_model_comparison.png` — Overall 7-Model Holdout Validation Dashboard

- **What it represents:** A four-panel summary comparing all seven candidate models on the 48-day chronological holdout (`2015-06-14` to `2015-07-31`) across **RMSPE (%)**, **RMSE**, **MAE**, and **R²**, using independent axes so different metric scales are never distorted.
- **How to interpret it:** Shorter bars are better in the top-left (RMSPE), top-right (RMSE), and bottom-left (MAE) panels; longer bars are better in the bottom-right (R²) panel. Teal highlights the selected model (**LightGBM**), royal blue marks competing tree ensembles, slate gray marks linear baselines, and red marks the naive **Dummy Baseline**.
- **Conclusions:** All four tree-based ensembles dramatically outperform linear models and the mean baseline, cutting RMSPE from `44.57%` (Dummy) and `21.16%–21.50%` (Ridge/Linear) down to `14.33%–15.42%` and raising R² from `-0.0096` to `0.9377–0.9437`.
- **What to say when presenting:** *"Across every evaluation metric, non-linear tree ensembles deliver a step-change improvement over linear baselines on Rossmann's multi-store daily sales. LightGBM achieves the lowest RMSPE at 14.33% and lowest MAE at 596.7 sales units, explaining 94.3% of holdout variance."*

---

### 2. `02_rmspe_comparison.png` — Holdout RMSPE Comparison (Primary Selection Metric)

- **What it represents:** Horizontal bar ranking of all seven models by **Root Mean Square Percentage Error (RMSPE)**, calculated on the `45,884` holdout rows with non-zero actual sales (`7,636` zero-sales rows are excluded because percentage error divides by actual sales).
- **How to interpret it:** The vertical dotted line marks the winning threshold (`14.33%`). Models are sorted top-to-bottom from best to worst.
- **Conclusions:** **LightGBM** (`14.33%`) edges out **XGBoost** (`14.43%`) by `0.095` percentage points, followed by **Random Forest** (`14.86%`) and **HistGradientBoosting** (`15.42%`). Relative to the Dummy Baseline (`44.57%`), LightGBM reduces RMSPE by **67.8%**.
- **What to say when presenting:** *"Because Rossmann stores vary widely in size, RMSPE is the standard competition metric—it penalizes percentage mistakes equally across small and large stores. LightGBM wins our primary selection criterion at 14.33% RMSPE, cutting relative forecasting error by more than two-thirds compared to the baseline."*

---

### 3. `03_rmse_mae_comparison.png` — Holdout RMSE vs. MAE Comparison

- **What it represents:** Side-by-side comparison of **RMSE** (left, sensitive to large errors) and **MAE** (right, typical daily error in sales units) across all seven models on all `53,520` holdout rows (after clipping negative predictions to zero).
- **How to interpret it:** Notice that **LightGBM** achieves the lowest **MAE** (`596.68` vs. XGBoost `597.04`), whereas **XGBoost** achieves a slightly lower **RMSE** (`901.82` vs. LightGBM `907.27`).
- **Conclusions:** LightGBM is slightly more accurate on typical store-days (lower MAE and lower RMSPE), while XGBoost trims a few extreme high-sales errors slightly better (lower RMSE). Both clearly lead Random Forest (`930.78` RMSE / `616.51` MAE) and HistGradientBoosting (`948.56` RMSE / `627.58` MAE).
- **What to say when presenting:** *"Looking at unit sales errors reveals an important nuance: LightGBM has the best typical daily error (MAE 596.7), while XGBoost has a slightly lower RMSE (901.8 vs. 907.3). Because our selection criterion prioritizes percentage accuracy across stores (RMSPE), LightGBM remains the best overall fit."*

---

### 4. `04_r2_comparison.png` — Validation R² Score Comparison

- **What it represents:** Coefficient of determination (**R²**) measuring the proportion of daily sales variance explained by each model on the 48-day holdout.
- **How to interpret it:** `1.0` indicates perfect variance capture; `0.0` (vertical black line) equals predicting the training mean. Negative R² (`-0.0096` for Dummy Baseline) shows the holdout mean differs slightly from the pre-holdout training mean.
- **Conclusions:** Three distinct performance tiers emerge: Tier 1 (Tree ensembles: `0.9377`–`0.9437`), Tier 2 (Linear models: `0.8658`–`0.8748`), and Tier 3 (Dummy Baseline: `-0.0096`).
- **What to say when presenting:** *"Linear and Ridge regression already explain ~87% of variance thanks to our engineered calendar, store, and lag features, but tree ensembles capture the remaining non-linear interactions—such as store-specific promotion responses—pushing R² above 0.94."*

---

### 5. `05_model_ranking.png` — Multi-Metric Model Ranking Matrix

- **What it represents:** A rank heatmap (`#1` best to `#7` worst) comparing all seven models simultaneously across five metrics: Holdout RMSPE, Holdout MAE, Holdout RMSE, Holdout R², and 3-Fold CV Mean RMSPE.
- **How to interpret it:** Darker blue cells indicate `#1` or `#2` rankings; lighter yellow cells indicate `#6` or `#7`.
- **Conclusions:** No single model sweeps `#1` across every metric—**LightGBM** is `#1` on Holdout RMSPE and Holdout MAE (and `#2` on RMSE/R²), while **XGBoost** is `#1` on Holdout RMSE, Holdout R², and CV Mean RMSPE (and `#2` on Holdout RMSPE/MAE). Models `#3` through `#7` remain in consistent tiers.
- **What to say when presenting:** *"This ranking matrix summarizes the trade-off transparently: LightGBM and XGBoost clearly sit at the top of the leaderboard, splitting first and second place across the five evaluation dimensions, with LightGBM winning on the project's primary RMSPE metric."*

---

### 6. `06_cv_vs_holdout_rmspe.png` — 3-Fold Expanding Cross-Validation vs. Holdout RMSPE

- **What it represents:**
  - *Left panel:* 3-fold expanding-window `TimeSeriesSplit` CV Mean RMSPE (± 1 SD error bars) alongside Final 48-Day Holdout RMSPE for all 7 models.
  - *Right panel:* Period-by-period RMSPE trajectory from CV Fold 1 (`2015-01-21` to `2015-03-09`) → Fold 2 (`2015-03-10` to `2015-04-26`) → Fold 3 (`2015-04-27` to `2015-06-13`) → Final Holdout (`2015-06-14` to `2015-07-31`) for the top four tree models.
- **How to interpret it:** Large error bars in CV reflect higher RMSPE during CV Fold 1 (winter/early-2015 period: `25.7%–28.7%` for tree models) compared to spring/summer (`14.2%–17.5%`).
- **Conclusions:** Every model improves monotonically as training history expands from Fold 1 to Fold 3 and Holdout (`~26.8%` → `~16.1%` → `~14.6%` → `~14.3%` for LightGBM). Consistent improvement from CV to Holdout confirms there is no overfitting to earlier folds and no temporal leakage.
- **What to say when presenting:** *"Notice how all models have higher RMSPE in Fold 1 (Jan–Mar) and steadily improve in Folds 2, 3, and the final summer holdout as more historical data accumulates. On the untouched holdout, LightGBM reaches 14.33%—confirming strong out-of-time generalization."*

---

### 7. `07_efficiency_size_and_latency.png` — Serialized Artifact Size & Holdout Inference Latency

- **What it represents:** Operational deployment metrics measured directly on the saved `.joblib` validation artifacts:
  - *Left panel:* Model storage size in MB on a log scale.
  - *Right panel:* Batch prediction time (seconds) to score all `53,520` holdout rows. *(Note: original training durations were not recorded in the saved CSV logs and are not fabricated here.)*
- **How to interpret it:** Smaller file sizes mean lighter memory/deployment footprints (important for Streamlit Cloud and Git-tracked artifacts); lower inference latency means faster interactive forecasts.
- **Conclusions:** **Random Forest** requires **352.00 MB** on disk (even excluded from Git tracking via `.gitignore`), whereas **LightGBM** achieves better accuracy in just **1.14 MB** (**308× smaller** than Random Forest) and scores 53,520 rows in `0.459s` (`~8.6 microseconds/row`). **XGBoost** is `1.97 MB` with `0.182s` batch latency.
- **What to say when presenting:** *"Accuracy isn't everything—deployment footprint matters. Random Forest takes 352 MB on disk for worse accuracy, while our selected LightGBM model achieves the best RMSPE in just 1.14 MB and scores over 53,000 rows in under half a second."*

---

### 8. `08_selected_actual_vs_predicted.png` — LightGBM Actual vs. Predicted Sales

- **What it represents:**
  - *Left panel:* Daily mean sales across all 1,115 stores over the 48-day holdout (`2015-06-14` to `2015-07-31`), comparing actuals against LightGBM predictions.
  - *Right panel:* Row-level Actual vs. Predicted scatter plot (`12,000`-row sample from `53,520` holdout rows) with the ideal `y = x` line.
- **How to interpret it:** Tight alignment on the left shows accurate capture of weekly cyclical peaks, Sunday drops, and biweekly promotion waves; tight clustering around the red diagonal on the right reflects `R² = 0.9430`.
- **Conclusions:** LightGBM tracks both the weekly rhythm and biweekly promo surges closely, with slight conservative under-prediction on extreme peak sales days (`>20,000` sales).
- **What to say when presenting:** *"On the left, LightGBM follows the exact weekly and biweekly promotional waves across all 1,115 stores over the 48-day holdout. On the right, individual store-day predictions cluster tightly along the ideal diagonal with an R² of 0.943."*

---

### 9. `09_selected_residual_analysis.png` — LightGBM Holdout Residual Diagnostics

- **What it represents:** Residual analysis (`Residual = Predicted - Actual`) for LightGBM on the `53,520` holdout rows:
  - *Left panel:* Histogram of residuals (clipped to `[-5,000, +5,000]` for readability) with zero, mean (`+108.4`), and median (`+31.4`) markers.
  - *Right panel:* Residuals vs. Predicted Sales with `±2 SD` (`±1,802`) bands.
- **How to interpret it:** The sharp spike near `0` corresponds to closed store days (`7,636` zero-sales rows where predictions are near zero, MAE `13.9`). Residuals are centered close to zero with slightly heavier tails at high predicted volumes.
- **Conclusions:** The model exhibits minimal systematic bias (median residual `+31.4` sales units) and stable error variance for typical store volumes (`1,000`–`15,000`), while rare extreme-volume spikes (`>20,000`) produce negative residuals (under-prediction).
- **What to say when presenting:** *"Residuals are tightly centered near zero (median +31 sales), with the sharp spike at zero representing closed days. Most store-days fall well within ±1,800 sales, with occasional extreme-volume spikes being the main source of large errors."*

---

### 10. `10_selected_feature_importance.png` — Top 20 LightGBM Feature Importances

- **What it represents:** Top 20 predictors ranked by LightGBM split importance out of the 61 engineered features, color-coded by feature group (`Causal Sales History`, `Calendar`, `Store / Promo2 / Competition`, `Daily Inputs`).
- **How to interpret it:** Higher split counts indicate features LightGBM relied on most frequently across its 200 trees (`num_leaves=63`) to partition daily store sales.
- **Conclusions:** All four engineered feature groups contribute strongly: `CompetitionDistance` (`1,210`) and `day_of_year` (`1,164`) lead overall, followed closely by causal sales history (`sales_rolling_28d_mean`, `sales_lag_49d`, `sales_rolling_28d_std`, `sales_lag_56d`, `sales_lag_70d`), cyclical encodings (`doy_sin`, `dom_sin`, `doy_cos`, `dom_cos`), and daily drivers (`DayOfWeek`, `Promo`, `Open`).
- **What to say when presenting:** *"This validates our feature engineering: LightGBM draws heavily on store competition context, seasonal calendar encodings, and our leakage-free causal sales history (49-day/56-day lags and 28-day rolling mean/std), alongside Promo and DayOfWeek."*

---

### 11. `11_error_by_sales_level_and_month.png` — Error Breakdown by Sales Volume & Month

- **What it represents:**
  - *Left panel:* LightGBM holdout MAE across seven actual sales buckets (`zero`, `(0, 1k]`, `(1k, 5k]`, `(5k, 10k]`, `(10k, 15k]`, `(15k, 20k]`, `>20k`) annotated with sample counts (`n`).
  - *Right panel:* Monthly comparison within the holdout window (`2015-06` [18,955 rows] vs. `2015-07` [34,565 rows]) showing both MAE and RMSPE (%).
- **How to interpret it:** Note the tiny `(0, 1k]` bucket (`n = 13` rows out of `53,520`) where small denominators inflate percentage error (`103.2%` RMSPE in CSV), whereas core volume buckets `(5k, 10k]` (`n = 28,125`) and `(10k, 15k]` (`n = 5,571`) achieve `12.2%` and `11.1%` RMSPE respectively.
- **Conclusions:** Error scales naturally with store sales magnitude (MAE `536` in `(1k, 5k]` vs. `2,752` in `>20k`, `n = 234`). July (`MAE 624.0`, `RMSPE 14.70%`) is slightly harder to forecast than the second half of June (`MAE 546.9`, `RMSPE 13.60%`) because July represents a longer forecast horizon further from the `2015-06-13` training cutoff.
- **What to say when presenting:** *"In the high-density core sales range of 5,000 to 15,000 units—which covers over 63% of all holdout days—LightGBM achieves 11%–12% RMSPE. Errors rise gracefully in rare >20k outlier days and slightly in July as the forecast horizon extends further from training."*
