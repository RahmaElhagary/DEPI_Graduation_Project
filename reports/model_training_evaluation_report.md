# Rossmann Model Training and Evaluation

## Summary

The selected model is **lightgbm**, chosen by the lowest validation
RMSPE (the Rossmann competition metric) on the untouched chronological
holdout. It was tuned using only earlier training dates, then refit on all
labeled rows for final test forecasting.

| Selected model result | Value |
|---|---:|
| Validation period | 2015-06-14 to 2015-07-31 |
| Validation rows | 53,520 |
| Training rows before holdout | 963,689 |
| Predictors | 61 |
| MAE | 596.6842 |
| RMSE | 907.2711 |
| RMSPE (non-zero sales) | 0.1433 |
| R² | 0.9430 |
| Selected hyperparameters | `{"num_leaves": 63}` |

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

| model                  | mae       | rmse      | rmspe  | r2      |
| ---------------------- | --------- | --------- | ------ | ------- |
| lightgbm               | 596.6842  | 907.2711  | 0.1433 | 0.9430  |
| xgboost                | 597.0396  | 901.8169  | 0.1443 | 0.9437  |
| random_forest          | 616.5072  | 930.7832  | 0.1486 | 0.9400  |
| hist_gradient_boosting | 627.5765  | 948.5558  | 0.1542 | 0.9377  |
| ridge_regression       | 926.8733  | 1344.9980 | 0.2116 | 0.8748  |
| linear_regression      | 958.7136  | 1392.1725 | 0.2150 | 0.8658  |
| dummy_baseline         | 2834.9049 | 3818.9748 | 0.4457 | -0.0096 |

Cross-validation search summary:

| model                  | parameter_candidates | folds | mean_cv_rmspe |
| ---------------------- | -------------------- | ----- | ------------- |
| dummy_baseline         | 1                    | 3     | 0.4660        |
| hist_gradient_boosting | 1                    | 3     | 0.2049        |
| lightgbm               | 2                    | 3     | 0.1917        |
| linear_regression      | 1                    | 3     | 0.2489        |
| random_forest          | 2                    | 3     | 0.1890        |
| ridge_regression       | 2                    | 3     | 0.2547        |
| xgboost                | 2                    | 3     | 0.1873        |

The comparison table reports each tuned model's holdout scores, using its best
cross-validated parameter setting. The holdout is used for model selection and
is therefore not an unbiased estimate of performance after this comparison.

## Residual and error analysis

The saved validation predictions include residuals (prediction minus actual).
Detailed grouped results are saved in `reports/error_analysis_by_store.csv`,
`reports/error_analysis_by_month.csv`, and
`reports/error_analysis_by_sales_level.csv`.

- Highest monthly MAE: 2015-07 (MAE 623.99,
  mean residual 155.18, 34,565 rows).
- Highest per-store MAE: store 909 (MAE
  3929.69, mean residual -1894.85,
  48 rows).
- Highest sales-level MAE: >20k (MAE
  2752.14, mean residual
  -2397.27, 234 rows).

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
