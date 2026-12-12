# Retail Demand Forecasting & Sales Prediction System

A machine learning project that analyzes historical retail sales and forecasts **daily sales for the next 48 days** for 1,115 Rossmann stores. It includes a full data-science pipeline (cleaning, EDA, feature engineering, multi-model training, evaluation) and an interactive **Streamlit web app**.

**Live demo:** [https://depigraduationproject-she42xqf5bjpwpjitf5vwj.streamlit.app](https://depigraduationproject-she42xqf5bjpwpjitf5vwj.streamlit.app/)

---

## Table of Contents

1. [Project Description](#project-description)
2. [Results](#results)
3. [Streamlit App](#streamlit-app)
4. [Project Resources](#project-resources)
5. [Libraries Used](#libraries-used)
6. [How to Run the Project](#how-to-run-the-project)
7. [Repository Structure](#repository-structure)
8. [Dataset](#dataset)
9. [Exploratory Data Analysis](#exploratory-data-analysis)
10. [Feature Engineering](#feature-engineering)
11. [Model Training and Evaluation](#model-training-and-evaluation)
12. [Team Members and Contributions](#team-members-and-contributions)
13. [Project Status](#project-status)

---

## Project Description

Retail stores need to know how much they will sell in the coming weeks to plan inventory and staffing. This project uses the **Rossmann Store Sales** dataset (Kaggle) to predict each store's daily sales.

**Workflow**

1. Data Cleaning
2. Exploratory Data Analysis (EDA)
3. Feature Engineering (61 predictors, no data leakage)
4. Model Training and MLflow Experiment Tracking (7 models compared)
5. Model Evaluation and Reporting
6. Streamlit web app for forecasting and exploring results

**Selected model:** LightGBM, chosen for the lowest RMSPE on a chronological holdout (last 48 days of labeled data).

## Results

| **Model** | **Validation R²** | **Validation RMSPE** |
|---|---:|---:|
| LightGBM (selected) | 0.9430 | 14.33% |
| XGBoost | 0.9437 | 14.43% |
| Random Forest | 0.9400 | 14.86% |
| HistGradientBoosting | 0.9377 | 15.42% |
| Ridge Regression | 0.8748 | 21.16% |
| Linear Regression | 0.8658 | 21.50% |
| Dummy Baseline | -0.0096 | 44.57% |

RMSPE (the competition metric, lower is better) excludes zero-sales rows. R² is the share of sales variance explained (higher is better).

## Streamlit App

The app (`app.py`) has four pages:

| **Page** | **What it does** |
|---|---|
| **Overview** | Key numbers (stores, training days, best model) and the total sales trend. |
| **Model Comparison** | Metrics of all 7 models and the top features of the selected model. |
| **Store Forecast** | Pick a store and date range (2015-08-01 → 2015-09-17), see the daily forecast with recent history, test a promo scenario (as scheduled / force on / force off), and download the forecast as CSV. Uses our trained LightGBM model (`models/best_model.joblib`). |
| **Any Dataset** | Upload any **daily** sales table (CSV / Parquet / Excel), choose the date, target and optional group columns, and the app trains a LightGBM model on it, validates on the last days, and forecasts ahead. A one-click **Rossmann demo** is included. |

**Notes on "Any Dataset"**

- Data must be daily (or finer; it is summed per day).
- It needs enough history: more than `horizon + longest lag + 28` days.
- Optional: a *future file* with the forecast dates and columns known in advance (promo, holiday). Without it, the horizon is chosen with a slider.
- This page **trains a new model** on the uploaded data using the same method as the project; it does not reuse the saved Rossmann model, which only fits Rossmann's 61 features.
- Engine code: `src/generic_forecast.py`.

## Project Resources

- [Project Presentation](docs/Project_Presentation.pdf)
- [Project Infographic](docs/Project_Infographic.png)
- [Model Comparison Report](MODEL_COMPARISON_REPORT.md)
- [MLflow Experiment Tracking Guide](MLFLOW_GUIDE.md)
- [Presentation Charts & Talking Points (`img_presen_ml/`)](img_presen_ml/ML_Model_Comparison_Report.md)

## Libraries Used

All dependencies are listed in `requirements.txt`.

| **Library** | **Purpose** |
|---|---|
| `pandas`, `numpy` | Data loading, cleaning, and numerical work |
| `pyarrow` | Reading/writing Parquet files |
| `matplotlib` | Static figures for EDA and evaluation reports |
| `scikit-learn` | Dummy, Linear, Ridge, Random Forest, HistGradientBoosting, time-series CV, metrics |
| `lightgbm` | Selected model and the engine behind "Any Dataset" |
| `xgboost` | Compared gradient-boosting model |
| `joblib` | Saving and loading trained models |
| `mlflow` | Experiment tracking (metrics, models, reports) |
| `streamlit` | Web app |
| `plotly` | Interactive charts in the app |
| `ipython`, `ipykernel` | Running the notebooks |
| `openpyxl` *(optional)* | Uploading `.xlsx` files in the "Any Dataset" page |

## How to Run the Project

### Requirements

- Python 3.10 or newer
- Git

### 1. Get the code and install the packages

```bash
git clone https://github.com/RahmaElhagary/DEPI_Graduation_Project.git
cd DEPI_Graduation_Project

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Streamlit app

```bash
streamlit run app.py
```

Open the address shown in the terminal (usually [http://localhost:8501](http://localhost:8501/)).

- The cleaned data (`data/cleaned/`) and processed features (`data/processed/`) are already in the repository, so the app runs without any extra step.
- The **Store Forecast** page loads `models/best_model.joblib`. If the file is missing, the app trains the selected LightGBM configuration automatically on first use (about a minute) and saves it.
- The **Any Dataset** page takes about 30–60 seconds to train.

### 3. (Optional) Re-run the pipeline from the project root

```bash
python -m src.feature_engineering   # builds data/processed/
python -m src.evaluation            # trains, compares, and saves models and reports
```

`src.evaluation` tunes seven models and can take a long time.

### 4. Rebuild or View MLflow Experiments & Presentation Charts

Rebuild the complete 7-model MLflow experiment and `img_presen_ml/` presentation charts from the saved model artifacts (without retraining):

```bash
python -m src.mlflow_tracking
```

Start the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

See [MLFLOW_GUIDE.md](MLFLOW_GUIDE.md) and [MODEL_COMPARISON_REPORT.md](MODEL_COMPARISON_REPORT.md) for full details.

### 5. Run the tests

```bash
python -m unittest tests.test_evaluation tests.test_historical_features tests.test_mlflow_tracking
```

## Repository Structure

```text
DEPI_Graduation_Project/
│
├── app.py
├── requirements.txt
│
├── data/
│   ├── cleaned/
│   └── processed/
│
├── notebooks/
│   ├── Data_cleaning_notebook.ipynb
│   └── exploratory_data_analysis.ipynb
│
├── src/
│   ├── feature_engineering/
│   ├── evaluation.py
│   ├── generic_forecast.py
│   ├── mlflow_tracking.py
│   └── presentation_visualizations.py
│
├── models/
│
├── predictions/
│
├── reports/
│
├── img_presen_ml/        # High-res (300 DPI) presentation charts & report
│
├── tests/
│
├── docs/
│   ├── Project_Presentation.pdf
│   └── Project_Infographic.png
│
├── MLFLOW_GUIDE.md
├── MODEL_COMPARISON_REPORT.md
└── README.md
```

## Dataset

This project uses the **Rossmann Store Sales** dataset from Kaggle.

Original dataset: [Rossmann Store Sales – Kaggle](https://www.kaggle.com/c/rossmann-store-sales/data)

The cleaned datasets are stored in `data/cleaned/`:

- `train_cleaned.parquet` — Historical training data, including sales.
- `test_cleaned.parquet` — Data for the final forecasting period; it does not contain actual sales or customer counts.
- `store_cleaned.parquet` — Store metadata.

See `data/cleaned/notes_data.md` for data-cleaning decisions, dataset details, and instructions.

Load the cleaned data:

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

The pipeline writes chronological train/validation splits and the final train/test feature datasets to `data/processed/`. See `reports/feature_engineering_report.md` for the feature definitions and validation details.

**Summary:** 61 numeric predictors in four groups:

| **Group** | **Count** | **Examples** |
|---|---:|---|
| Daily inputs | 4 | `DayOfWeek`, `Open`, `Promo`, `SchoolHoliday` |
| Calendar | 20 | year, month, week, payday-window flags, sin/cos encodings |
| Store, competition, Promo2, holidays | 28 | competition distance/duration, Promo2 status, one-hot encodings |
| Causal sales history | 9 | lags at 49/56/70 days, 28-day rolling mean/std/count |

**Leakage prevention:** the minimum sales lag is 49 days, which is longer than the 48-day forecast horizon. Lags are joined by exact `(Store, Date)`. The validation split is chronological (starting 2015-06-14). `Customers` is never used because it is unavailable at inference time.

## Model Training and Evaluation

Run model tuning, chronological validation, error analysis, final refitting, and test forecasting from the project root:

```bash
python -m src.evaluation
```

The workflow compares a mean `DummyRegressor`, standardized Linear and Ridge regression, the previous `HistGradientBoostingRegressor` baseline, Random Forest, LightGBM, and XGBoost. Ridge and tree-model hyperparameters are tuned using three expanding-window `TimeSeriesSplit` folds, each with a 48-calendar-day validation window. Stores from a single date stay in the same fold. The final 48 days of labeled data (2015-06-14 to 2015-07-31) remain the model-comparison holdout; the Kaggle test data is used only for forecasting with the chosen model. RMSPE excludes zero-sales rows; negative predictions are clipped to zero.

The selected model and detailed experiment/error-analysis report are saved to `reports/model_training_evaluation_report.md`. Other outputs include per-model validation artifacts and the selected full-data model under `models/`, validation and Kaggle-format test predictions under `predictions/`, CV and comparison tables and error-analysis CSVs under `reports/`, and residual and group-error plots under `reports/figures/`. Metrics, models, predictions, and the report are also logged to the local MLflow experiment `rossmann-sales-forecasting`.

Because these are regression models, classification accuracy is not defined; the results table above reports R² and RMSPE instead.

## Team Members and Contributions

### Rahma — Project Lead & Data Engineer

- Led the project: organized the team, the GitHub repository, and the delivery.
- Data cleaning: cleaned the Rossmann `train`, `test`, and `store` files (`notebooks/Data_cleaning_notebook.ipynb`) and produced the cleaned Parquet datasets in `data/cleaned/`.
- Documented every cleaning decision in `data/cleaned/notes_data.md`.
- Built and deployed the Streamlit web app (`app.py`, `src/generic_forecast.py`).
- Prepared the final project presentation.

### Ahmed — EDA, Visualization & MLflow Setup

- Performed the exploratory data analysis (`notebooks/exploratory_data_analysis.ipynb`): sales distribution, weekday, promotion, and store-type effects, and seasonality.
- Created the figures in `reports/figures/` and wrote `reports/exploratory_data_analysis_report.md`.
- Set up MLflow experiment tracking (`rossmann-sales-forecasting`) used by the training workflow.

### Ali — Feature Engineering

- Designed and implemented the reusable feature pipeline in `src/feature_engineering/` (calendar, store/competition/Promo2, and sales history features): 61 numeric predictors.
- Prevented data leakage: sales lags of at least 49 days (longer than the 48-day horizon), exact `(Store, Date)` joins, and exclusion of `Customers`.
- Created the chronological train/validation split and wrote `reports/feature_engineering_report.md`.
- Wrote unit tests for the history features (`tests/test_historical_features.py`).

### Ali & Elsaeed — ML Modeling

- Built the training workflow in `src/evaluation.py` and trained seven models: Dummy baseline, Linear, Ridge, HistGradientBoosting, Random Forest, LightGBM, and XGBoost.
- Tuned hyperparameters with expanding-window `TimeSeriesSplit` (three folds of 48 days).
- Selected the final model, refit it on all labeled data, and saved it to `models/`; generated the test forecasts.

### Ali & Mohammed — Evaluation & Reporting

- Compared the models on the final 48-day chronological holdout using R², MAE, RMSE, and RMSPE.
- Carried out error analysis (residual and group-error plots and tables) and wrote `reports/model_training_evaluation_report.md`.
- Wrote unit tests for the evaluation code (`tests/test_evaluation.py`).

## Project Status

Data cleaning, EDA, feature engineering, multi-model training, chronological cross-validation, final holdout comparison, error analysis, report generation, and the deployed Streamlit app are implemented.
