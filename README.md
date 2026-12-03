# Retail Demand Forecasting & Sales Prediction System

## Project Overview
A machine learning project that analyzes historical retail sales and predicts future sales using time-based features and regression models.

## Project Workflow
1. Data Cleaning
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Model Training and MLflow Experiment Tracking
5. Model Evaluation and Reporting

## Dataset
This project uses the **Rossmann Store Sales** dataset from Kaggle.

Original dataset: [Rossmann Store Sales – Kaggle](https://www.kaggle.com/c/rossmann-store-sales/data)

The cleaned datasets are stored in `data/cleaned/`:

- `train_cleaned.parquet` — Historical training data, including sales.
- `test_cleaned.parquet` — Data for the final forecasting period; it does not contain actual sales or customer counts.
- `store_cleaned.parquet` — Store metadata.

See `data/cleaned/notes_data.md` for data-cleaning decisions, dataset details, and instructions.

## Repository Structure
- `data/cleaned/` — Cleaned datasets and data documentation.
- `data/processed/` — Processed datasets and time-based data splits.
- `notebooks/` — Jupyter notebooks for exploration and analysis.
- `src/` — Reusable Python modules and pipelines.
- `models/` — Saved trained models.
- `predictions/` — Validation and test predictions.
- `reports/` — EDA findings, evaluation results, and figures.

## Setup
Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Load the Cleaned Data
```python
import pandas as pd

train = pd.read_parquet("data/cleaned/train_cleaned.parquet")
test = pd.read_parquet("data/cleaned/test_cleaned.parquet")
store = pd.read_parquet("data/cleaned/store_cleaned.parquet")
```

## Exploratory Data Analysis
The EDA notebook (`notebooks/exploratory_data_analysis.ipynb`) analyzes open-store sales only. Key observations:

- Sales are right-skewed; high values are kept because they represent genuine sales.
- Sunday's high average is not comparable to other days, since only 33 stores open on Sundays. Among days with full store coverage, Monday is highest and Saturday lowest.
- Promotion days average about 39% higher sales than non-promotion days (descriptive comparison, not a causal effect).
- Store type B has the highest average sales.

Figures are saved under `reports/figures/`. See `reports/exploratory_data_analysis_report.md` for details.

## Feature Engineering
Run the reusable feature pipeline from the project root:

```bash
python -m src.feature_engineering
```

The pipeline writes chronological train/validation splits and the final
train/test feature datasets to `data/processed/`. See
`reports/feature_engineering_report.md` for the feature definitions and
validation details.

**Summary:** 61 numeric predictors in four groups:

| Group | Count | Examples |
|---|---:|---|
| Daily inputs | 4 | `DayOfWeek`, `Open`, `Promo`, `SchoolHoliday` |
| Calendar | 20 | year, month, week, payday-window flags, sin/cos encodings |
| Store, competition, Promo2, holidays | 28 | competition distance/duration, Promo2 status, one-hot encodings |
| Causal sales history | 9 | lags at 49/56/70 days, 28-day rolling mean/std/count |

**Leakage prevention:** the minimum sales lag is 49 days, which is longer than
the 48-day forecast horizon. Lags are joined by exact `(Store, Date)`. The
validation split is chronological (starting 2015-06-14). `Customers` is never
used because it is unavailable at inference time.

## Model Training and Evaluation
Run model tuning, chronological validation, error analysis, final refitting,
and test forecasting from the project root:

```bash
python -m src.evaluation
```

The workflow compares a mean `DummyRegressor`, standardized Linear and Ridge
regression, the previous `HistGradientBoostingRegressor` baseline, Random
Forest, LightGBM, and XGBoost. Ridge and tree-model
hyperparameters are tuned using three expanding-window `TimeSeriesSplit` folds,
each with a 48-calendar-day validation window. Stores from a single date stay
in the same fold. The final 48 days of labeled data (2015-06-14 to 2015-07-31)
remain the model-comparison holdout; the Kaggle test data is used only for
forecasting with the chosen model. RMSPE excludes zero-sales rows; negative
predictions are clipped to zero.

The selected model and detailed experiment/error-analysis report are saved to
`reports/model_training_evaluation_report.md`. Other outputs include per-model
validation artifacts and the selected full-data model under `models/`,
validation and Kaggle-format test predictions under `predictions/`, CV and
comparison tables and error-analysis CSVs under `reports/`, and residual and
group-error plots under `reports/figures/`. Metrics, models, predictions, and
the report are also logged to the local MLflow experiment
`rossmann-sales-forecasting`.

Because these are regression models, classification accuracy is not defined.
The table below reports each model's holdout R² (variance explained; higher is
better) and RMSPE (the competition error metric; lower is better). RMSPE
excludes zero-sales rows.

| Model | Validation R² | Validation RMSPE |
|---|---:|---:|
| LightGBM | 0.9430 (94.30%) | 14.33% |
| XGBoost | 0.9437 (94.37%) | 14.43% |
| Random Forest | 0.9400 (94.00%) | 14.86% |
| HistGradientBoosting | 0.9377 (93.77%) | 15.42% |
| Ridge Regression | 0.8748 (87.48%) | 21.16% |
| Linear Regression | 0.8658 (86.58%) | 21.50% |
| Dummy Baseline | -0.0096 (-0.96%) | 44.57% |

Generated model binaries, predictions, evaluation tables, figures, and the
local MLflow database are ignored by Git to avoid committing large run
artifacts. The Markdown evaluation report remains versionable.

View the tracked experiments with MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Team Responsibilities
- **Rahma** — Project Lead & Data Engineer
- **Ahmed** — EDA, Visualization & MLflow Setup
- **Ali** — Feature Engineering
- **Ali & Elsaeed** — ML Modeling
- **Ali & Mohammed** — Evaluation & Reporting

## Project Status
Data cleaning, EDA, feature engineering, multi-model training, chronological
cross-validation, final holdout comparison, error analysis, and report
generation are implemented.
