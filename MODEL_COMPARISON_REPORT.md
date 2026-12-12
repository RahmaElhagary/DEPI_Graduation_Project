# Rossmann Store Sales Forecasting — Technical Model Comparison & Selection Report

## 1. Executive Summary

This report provides a rigorous, reproducible technical comparison of **all seven machine learning models** evaluated in the Rossmann Store Sales Forecasting project. All metrics are computed on the untouched **48-day chronological holdout** (`2015-06-14` through `2015-07-31`, `53,520` rows across `1,115` stores) after hyperparameter tuning on three earlier expanding-window `TimeSeriesSplit` folds.

- **Selected Model:** **LightGBM (`LGBMRegressor`, `num_leaves=63`)**
- **Primary Selection Criterion:** Lowest holdout **RMSPE** (Root Mean Square Percentage Error on non-zero sales rows, `n = 45,884`), with **RMSE** as tie-breaker.
- **Holdout Performance (Selected Model):**
  - **RMSPE:** `0.143344` (**14.33%**) — **67.84% relative reduction** vs. Dummy Baseline (`44.57%`)
  - **MAE:** `596.68` sales units (best of all 7 models)
  - **RMSE:** `907.27` sales units (#2 overall)
  - **R²:** `0.9430` (#2 overall)
  - **Artifact Size:** `1.14 MB` (`1,196,328` bytes validation / `1,198,369` bytes final refit)

---

## 2. Experimental Setup & Leakage Controls

### Dataset & Chronological Split
| Partition | Date Range | Rows | Unique Dates | Purpose |
|---|---|---:|---:|---|
| Pre-Holdout Training (`train_split_processed`) | `2013-01-01` → `2015-06-13` | `963,689` | `894` | 3-fold expanding CV + holdout model fitting |
| Chronological Holdout (`val_split_processed`) | `2015-06-14` → `2015-07-31` | `53,520` | `48` | Final model comparison & selection (`7,636` zero-sales rows) |
| Full Labeled Training (`train_processed`) | `2013-01-01` → `2015-07-31` | `1,017,209` | `942` | Final refitting of selected model only |
| Kaggle Test (`test_processed`) | `2015-08-01` → `2015-09-17` | `41,088` | `48` | Unlabeled future forecast (`856` stores; **no ground-truth Sales**) |

### Leakage Prevention Guarantees
1. **Strict Causal Sales History:** All target-derived features (`sales_lag_49d`, `sales_lag_56d`, `sales_lag_70d`, `sales_rolling_28d_mean`, `sales_rolling_28d_std`, `sales_rolling_28d_count`, and missing flags) use a **minimum lag of 49 days**, strictly greater than the 48-day forecast horizon.
2. **Exclusion of `Customers`:** `Customers` is unavailable at inference time and excluded from all 61 numeric predictors.
3. **Date-Grouped Splitting:** `chronological_splits()` splits by unique calendar dates so stores from the same day never cross a fold boundary.
4. **No Test-Set Selection:** `test_processed.parquet` contains no `Sales` labels and is never used for tuning or model selection.
5. **Post-Processing:** Negative predictions are clipped to `0.0` before computing MAE, RMSE, RMSPE, and R². Closed days (`Open == 0`) are additionally guarded to `0` in `app.py` interactive inference.

---

## 3. Complete 7-Model Comparison Table

| Rank (RMSPE) | Model | Family | Selected / Tuned Hyperparameters | Holdout RMSPE | Holdout RMSE | Holdout MAE | Holdout R² | 3-Fold CV Mean RMSPE (± SD) | Artifact Size | Holdout Batch Latency (53.5k rows) |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1 (Selected)** | **LightGBM** | Gradient Boosted Trees | `num_leaves=63` (`n_estimators=200, lr=0.05`) | **0.1433 (14.33%)** | 907.27 | **596.68** | 0.9430 | 0.1917 ± 0.0664 | 1.14 MB | 0.459s |
| **2** | **XGBoost** | Gradient Boosted Trees | `max_depth=8` (`n_estimators=150, lr=0.05, hist`) | 0.1443 (14.43%) | **901.82** | 597.04 | **0.9437** | **0.1873 ± 0.0615** | 1.97 MB | 0.182s |
| **3** | **Random Forest** | Bagged Decision Trees | `max_depth=26` (`n_estimators=40, max_samples=0.25`) | 0.1486 (14.86%) | 930.78 | 616.51 | 0.9400 | 0.1890 ± 0.0624 | 352.00 MB | 0.304s |
| **4** | **HistGradientBoosting** | Gradient Boosted Trees | Fixed baseline (`max_iter=120, lr=0.08, max_leaf_nodes=31, l2=1.0`) | 0.1542 (15.42%) | 948.56 | 627.58 | 0.9377 | 0.2049 ± 0.0723 | 0.45 MB | 0.395s |
| **5** | **Ridge Regression** | Regularized Linear | `alpha=10.0` (`StandardScaler + lsqr`) | 0.2116 (21.16%) | 1,345.00 | 926.87 | 0.8748 | 0.2547 ± 0.0765 | 0.005 MB | 0.043s |
| **6** | **Linear Regression** | Linear Regression | Default (`StandardScaler + LinearRegression`) | 0.2150 (21.50%) | 1,392.17 | 958.71 | 0.8658 | 0.2489 ± 0.1031 | 0.005 MB | 0.029s |
| **7** | **Dummy Baseline** | Naive Baseline | `strategy="mean"` | 0.4457 (44.57%) | 3,818.97 | 2,834.90 | -0.0096 | 0.4660 ± 0.0367 | 0.003 MB | 0.0004s |

> **Note on Training Duration:** Training wall-clock durations were not logged during the original `src/evaluation.py` run (`2026-12-03`) and are therefore omitted from the historical comparison rather than estimated. `src/evaluation.py` now records exact `training_time_seconds` whenever full training is re-executed. Artifact sizes and batch inference latencies above were directly measured on the saved validation `.joblib` models.

---

## 4. Cross-Validation Fold Breakdown (Best Candidate per Model)

Three expanding-window `TimeSeriesSplit` folds, each covering `48` unique calendar days (`53,520` rows/fold):

- **Fold 1:** `2015-01-21` to `2015-03-09` (`803,129` training rows)
- **Fold 2:** `2015-03-10` to `2015-04-26` (`856,649` training rows)
- **Fold 3:** `2015-04-27` to `2015-06-13` (`910,169` training rows)

| Model | Fold 1 RMSPE | Fold 2 RMSPE | Fold 3 RMSPE | CV Mean RMSPE | Holdout RMSPE |
|---|---:|---:|---:|---:|---:|
| **LightGBM (`num_leaves=63`)** | 0.2679 | 0.1610 | 0.1461 | 0.1917 | **0.1433** |
| **XGBoost (`max_depth=8`)** | **0.2573** | 0.1625 | **0.1421** | **0.1873** | 0.1443 |
| **Random Forest (`max_depth=26`)** | 0.2606 | **0.1607** | 0.1458 | 0.1890 | 0.1486 |
| **HistGradientBoosting** | 0.2874 | 0.1753 | 0.1522 | 0.2049 | 0.1542 |
| **Ridge Regression (`alpha=10.0`)** | 0.3429 | 0.2143 | 0.2069 | 0.2547 | 0.2116 |
| **Linear Regression** | 0.3677 | 0.1843 | 0.1946 | 0.2489 | 0.2150 |
| **Dummy Baseline** | 0.5009 | 0.4695 | 0.4277 | 0.4660 | 0.4457 |

**Key Observation:** Every model exhibits higher percentage error in Fold 1 (early 2015) and improves substantially as training history grows through Fold 2, Fold 3, and the final June–July holdout.

---

## 5. Model Selection Justification & Trade-Offs

### Why LightGBM Is Selected
1. **Best on Primary Metric (RMSPE = 14.33%):** LightGBM achieves the lowest RMSPE (`0.143344`) on the untouched chronological holdout, directly matching the Rossmann forecasting objective where relative percentage accuracy across stores of all sizes matters most.
2. **Lowest Typical Daily Error (MAE = 596.68):** LightGBM also achieves the lowest MAE (`596.68` vs. XGBoost `597.04`) and lowest median absolute error (`427.25` vs. XGBoost `434.23`).
3. **Production-Friendly Footprint (1.14 MB):** `models/best_model.joblib` is only `1.14 MB`, making it fast to serialize, version, and serve inside the Streamlit web application (`app.py`), while scoring `53,520` rows in `0.459s` (`~8.6 µs/row`).
4. **Rich Feature Utilization:** LightGBM effectively combines store metadata (`CompetitionDistance`, `competition_months_open`), seasonal calendar signals (`day_of_year`, `doy_sin`, `dom_sin`, `DayOfWeek`), promotional flags (`Promo`), and causal sales history (`sales_rolling_28d_mean`, `sales_lag_49d`, `sales_rolling_28d_std`, `sales_lag_56d`, `sales_lag_70d`).

### Key Engineering Trade-Offs
- **LightGBM vs. XGBoost (Very Close Runner-Up):**
  - *XGBoost strengths:* Slightly lower holdout RMSE (`901.82` vs. `907.27`), marginally higher R² (`0.9437` vs. `0.9430`), lower 3-fold CV mean RMSPE (`0.1873` vs. `0.1917`), and faster batch holdout scoring (`0.182s` vs. `0.459s`).
  - *LightGBM strengths:* Lower holdout RMSPE (`0.1433` vs. `0.1443`), lower holdout MAE (`596.68` vs. `597.04`), lower median absolute error (`427.25` vs. `434.23`), and smaller serialized model size (`1.14 MB` vs. `1.97 MB`).
  - *Conclusion:* LightGBM and XGBoost are statistically very close; LightGBM wins under the project's pre-specified holdout RMSPE selection rule, while XGBoost remains a strong backup candidate if RMSE or batch scoring speed becomes the primary constraint.
- **Tree Ensembles vs. Random Forest:**
  - Random Forest (`max_depth=26`) trails LightGBM by `+0.53` percentage points in RMSPE (`14.86%` vs. `14.33%`) while requiring **352.00 MB** of storage (`308×` larger than LightGBM) due to deep unpruned trees across 40 estimators.
- **Tree Ensembles vs. Linear / Ridge Regression:**
  - Linear models (`21.16%–21.50%` RMSPE, `0.866–0.875` R²) are tiny (`~5.4 KB`) and ultra-fast (`0.03s–0.04s`), but cannot learn non-linear store-type × promotion × seasonality interactions without manual interaction terms.

---

## 6. Error Analysis & Limitations

### Error Behavior of Selected Model (LightGBM)
- **Monthly Drift (`reports/error_analysis_by_month.csv`):** `2015-06` (`18,955` rows) achieved MAE `546.89` / RMSPE `13.60%`, whereas `2015-07` (`34,565` rows) rose to MAE `623.99` / RMSPE `14.70%` because later July dates lie further from the training cutoff (`2015-06-13`).
- **Sales-Volume Sensitivity (`reports/error_analysis_by_sales_level.csv`):**
  - Core volume `(5k, 10k]` (`28,125` rows, 52.5% of holdout): MAE `646.57`, RMSPE `12.20%`.
  - Upper-mid `(10k, 15k]` (`5,571` rows): MAE `1,019.16`, RMSPE `11.08%`.
  - Extreme peak `>20k` (`234` rows): MAE `2,752.14`, mean residual `-2,397.27` (under-prediction on rare extreme spikes).
  - Tiny `(0, 1k]` bucket (`13` rows): MAE `788.23`, RMSPE `103.18%` (demonstrating RMSPE's mathematical sensitivity when actual sales are very small).
  - Closed / zero-sales rows (`7,636` rows): MAE `13.90` (excluded from RMSPE).

### Limitations
1. **Single 48-Day Holdout Selection:** Using one final holdout after CV tuning means holdout metrics should be interpreted as model-comparison evidence rather than an unbiased future error guarantee.
2. **Compact Hyperparameter Grid:** Each tuned model explored two candidate settings to keep training tractable across ~1 million rows; broader Bayesian/early-stopping tuning or `log1p(Sales)` target training (directly optimizing RMSPE's log-ratio geometry) could further improve RMSPE.
3. **Unlabeled Test Set:** Kaggle's `test_cleaned.parquet` (`41,088` rows, `2015-08-01` to `2015-09-17`) has no ground-truth `Sales` column; test accuracy cannot be measured directly in this repository.

---

## 7. Final Forecasting Methodology

1. Build `61` leakage-free features via `python -m src.feature_engineering` (`min_lag = 49 days`, `Customers` excluded).
2. Tune and compare all 7 models chronologically (`python -m src.evaluation`), selecting **LightGBM (`num_leaves=63`)** by lowest holdout RMSPE.
3. Refit **LightGBM (`num_leaves=63`)** on all `1,017,209` labeled rows (`2013-01-01` → `2015-07-31`) and save to `models/best_model.joblib`.
4. Generate `predictions/test_predictions.csv` (`41,088` rows, Kaggle `Id,Sales` format) with non-negative clipping (and `Open == 0` → `0` in `app.py`).
5. Track all 7 models, CV folds, signatures, and comparison artifacts reproducibly in MLflow (`src/mlflow_tracking.py`).
