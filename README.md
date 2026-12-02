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
Run the baseline training and evaluation from the project root:

```bash
python -m src.evaluation
```

The script:

- Trains a `HistGradientBoostingRegressor` on the chronological training split
  (before 2015-06-14) and evaluates it on the validation split
  (2015-06-14 to 2015-07-31).
- Computes MAE, RMSE, RMSPE (non-zero sales only), and R².
- Refits the model on all labeled rows and forecasts the test period.
- Logs parameters, metrics, the model, and reports to MLflow
  (experiment `rossmann-sales-forecasting`).

**Model settings:** `learning_rate=0.08`, `max_iter=120`, `max_leaf_nodes=31`,
`l2_regularization=1.0`, `random_state=42`.

**Outputs:**

- `models/hist_gradient_boosting.joblib`
- `predictions/validation_predictions.parquet`
- `predictions/test_predictions.csv` (Kaggle submission format)
- `reports/evaluation_metrics.json`
- `reports/evaluation_report.md`

View the tracked experiments with MLflow:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Validation Results

Fill these values from `reports/evaluation_metrics.json` after running the evaluation.

| Metric | Value |
|---|---:|
| MAE | _TBD_ |
| RMSE | _TBD_ |
| RMSPE (non-zero sales) | _TBD_ |
| R² | _TBD_ |

## Team Responsibilities
- **Rahma** — Project Lead & Data Engineer
- **Ahmed** — EDA, Visualization & MLflow Setup
- **Ali** — Feature Engineering
- **Elsaeed** — ML Modeling
- **Mohammed** — Evaluation & Reporting

## Project Status
Data cleaning, EDA, feature engineering, baseline model training with MLflow
tracking, and chronological validation are implemented.

**Remaining work:**

- Train and compare additional models (e.g., linear baseline, LightGBM/XGBoost).
- Hyperparameter tuning with time-series cross-validation.
- Residual/error analysis by store, month, and sales level.
- Final model comparison table and evaluation report.
