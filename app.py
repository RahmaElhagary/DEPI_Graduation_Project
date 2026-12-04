"""Streamlit UI for the Rossmann Retail Demand Forecasting project.

Run from the project root:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.generic_forecast import ForecastConfig, read_table, run_forecast

ROOT = Path(__file__).resolve().parent
CLEANED = ROOT / "data" / "cleaned"
PROCESSED = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
IDENTIFIERS = {"Store", "Date"}
DAY_NAMES = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}

# Holdout results from reports/model_training_evaluation_report.md
MODEL_RESULTS = pd.DataFrame(
    {
        "Model": [
            "LightGBM", "XGBoost", "Random Forest", "HistGradientBoosting",
            "Ridge", "Linear Regression", "Dummy Baseline",
        ],
        "MAE": [596.68, 597.04, 616.51, 627.58, 926.87, 958.71, 2834.90],
        "RMSE": [907.27, 901.82, 930.78, 948.56, 1345.00, 1392.17, 3818.97],
        "RMSPE": [0.1433, 0.1443, 0.1486, 0.1542, 0.2116, 0.2150, 0.4457],
        "R2": [0.9430, 0.9437, 0.9400, 0.9377, 0.8748, 0.8658, -0.0096],
    }
)

st.set_page_config(page_title="Rossmann Sales Forecasting", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------
# Data and model loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_train() -> pd.DataFrame:
    train = pd.read_parquet(CLEANED / "train_cleaned.parquet")
    store = pd.read_parquet(CLEANED / "store_cleaned.parquet")[
        ["Store", "StoreType", "Assortment", "CompetitionDistance", "Promo2"]
    ]
    return train.merge(store, on="Store", how="left")


@st.cache_data(show_spinner=False)
def load_stores() -> pd.DataFrame:
    return pd.read_parquet(CLEANED / "store_cleaned.parquet")


@st.cache_data(show_spinner=False)
def load_test_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "test_processed.parquet")


@st.cache_resource(show_spinner=False)
def load_model() -> dict:
    """Load the saved model, or train the selected LightGBM config if missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    from lightgbm import LGBMRegressor  # imported lazily

    full = pd.read_parquet(PROCESSED / "train_processed.parquet")
    features = [c for c in full.columns if c not in IDENTIFIERS | {"Sales", "Id"}]
    model = LGBMRegressor(
        objective="regression", n_estimators=200, learning_rate=0.05,
        num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, n_jobs=-1, random_state=42, verbosity=-1,
    )
    model.fit(full[features], full["Sales"].to_numpy(dtype=np.float32))
    bundle = {"model": model, "features": features, "model_name": "lightgbm"}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def predict(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    preds = np.maximum(bundle["model"].predict(df[bundle["features"]]), 0)
    return np.where(df["Open"].to_numpy() == 0, 0, preds)  # closed store => 0 sales


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_overview() -> None:
    st.title("📈 Retail Demand Forecasting & Sales Prediction")
    st.caption("Rossmann Store Sales · DEPI Graduation Project")
    train = load_train()
    stores = load_stores()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stores", f"{stores['Store'].nunique():,}")
    c2.metric("Training rows", f"{len(train):,}")
    c3.metric("Best model", "LightGBM")
    c4.metric("Holdout R²", "0.943")

    st.markdown(
        f"""
**Data period:** {train['Date'].min():%Y-%m-%d} → {train['Date'].max():%Y-%m-%d}  
**Forecast period:** 2015-08-01 → 2015-09-17 (48 days)

**Workflow:** Data cleaning → EDA → Feature engineering (61 predictors) →
Model training with MLflow → Chronological validation & reporting.

Use the sidebar: **📤 Any Dataset** forecasts any uploaded daily data; the other pages explore the Rossmann data and its trained model.
"""
    )
    st.subheader("Total daily sales (all stores)")
    daily = train.groupby("Date", as_index=False)["Sales"].sum()
    st.plotly_chart(px.line(daily, x="Date", y="Sales"), width="stretch")


def _guess(columns, names, default=0):
    low = {c.lower().replace("_", "").replace(" ", ""): i for i, c in enumerate(columns)}
    for n in names:
        if n in low:
            return low[n]
    return default


def page_any_dataset() -> None:
    st.title("📤 Forecast Any Dataset")
    st.markdown(
        "Upload a **daily** table with a date and a numeric target (e.g. sales). The app builds "
        "features, validates on the last *horizon* days, trains a LightGBM model and forecasts the future."
    )
    source = st.radio("Data source", ["Upload my own data", "Use Rossmann demo data"], horizontal=True)

    future_df = None
    demo = source.startswith("Use")
    if demo:
        df = pd.read_parquet(CLEANED / "train_cleaned.parquet")
        future_df = pd.read_parquet(CLEANED / "test_cleaned.parquet")
        st.success("Rossmann demo loaded: train_cleaned (history) + test_cleaned (known future promos/holidays).")
    else:
        up = st.file_uploader("History file (CSV / Parquet / Excel)", type=["csv", "parquet", "xlsx", "xls"])
        up_future = st.file_uploader(
            "Optional: future file (dates to forecast + known columns such as promo). "
            "If omitted, you choose the horizon below.",
            type=["csv", "parquet", "xlsx", "xls"])
        if up is None:
            st.info("Upload a file to start, or switch to the Rossmann demo.")
            return
        df = read_table(up)
        future_df = read_table(up_future) if up_future is not None else None

    st.caption(f"{len(df):,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(8), width="stretch", hide_index=True)

    cols = list(df.columns)
    NONE = "— none —"
    c1, c2, c3 = st.columns(3)
    date_col = c1.selectbox("Date column", cols, index=_guess(cols, ["date", "ds", "day", "datetime", "timestamp"]))
    target_col = c2.selectbox("Target column (what to predict)", cols,
                              index=_guess(cols, ["sales", "y", "target", "revenue", "demand", "quantity", "value"], min(1, len(cols) - 1)))
    gi = _guess(cols, ["store", "storeid", "id", "item", "sku", "product", "group"], -1)
    group_col = c3.selectbox("Group column (e.g. store / product)", [NONE] + cols, index=gi + 1 if gi >= 0 else 0)

    others = [c for c in cols if c not in (date_col, target_col, group_col)]
    default_extra = [c for c in ["Open", "Promo", "StateHoliday", "SchoolHoliday"] if c in others] if demo else []
    extras = st.multiselect(
        "Extra known-in-advance columns (promo, holiday, open flag...)", others, default=default_extra,
        help="Only pick columns whose future values you know. Leave empty if unsure.")
    flag_col = st.selectbox("Force prediction to 0 when this column is 0 (optional)",
                            [NONE] + extras, index=(extras.index("Open") + 1) if "Open" in extras else 0)

    with st.expander("Advanced settings"):
        a1, a2 = st.columns(2)
        horizon = a1.slider("Forecast horizon (days)", 7, 90, 28,
                            disabled=future_df is not None,
                            help="Ignored when a future file is provided (its dates define the horizon).")
        history = a2.slider("Max history used (days)", 120, 1100, 365,
                            help="Longer history is slower; 365 is a good default.")
        log_target = st.checkbox("Log-transform target", value=False,
                                 help="Can help for heavily skewed data; try it and compare the validation score.")
        n_est = st.slider("Boosting rounds", 100, 600, 300, step=50)

    if st.button("🚀 Train & Forecast", type="primary"):
        cfg = ForecastConfig(
            date_col=date_col, target_col=target_col,
            group_col=None if group_col == NONE else group_col,
            extra_cols=extras, flag_col=None if flag_col == NONE else flag_col,
            horizon=horizon, max_history_days=history, log_target=log_target, n_estimators=n_est,
        )
        try:
            with st.spinner("Building features, validating, training and forecasting..."):
                st.session_state["gf_result"] = run_forecast(df, cfg, future_df)
        except ValueError as exc:
            st.session_state.pop("gf_result", None)
            st.error(str(exc))
            return

    res = st.session_state.get("gf_result")
    if res is None:
        return
    show_generic_results(res)


def show_generic_results(res: dict) -> None:
    st.divider()
    st.subheader("Results")
    m, b = res["scores"]["model"], res["scores"]["naive_baseline"]
    st.caption(
        f"Validation: last {res['horizon']} days ({res['val_start']:%Y-%m-%d} → {res['last_date']:%Y-%m-%d}), "
        f"{res['n_groups']} group(s), {res['n_features']} features. "
        + ("Future covariates from the uploaded future file." if res["used_future_file"]
           else "Future covariates repeated from the last week.")
    )
    k = st.columns(4)
    k[0].metric("RMSPE", f"{m['RMSPE']:.2%}", f"{(m['RMSPE'] - b['RMSPE']):+.2%} vs naive", delta_color="inverse")
    k[1].metric("MAE", f"{m['MAE']:,.1f}", f"{m['MAE'] - b['MAE']:+,.1f} vs naive", delta_color="inverse")
    k[2].metric("RMSE", f"{m['RMSE']:,.1f}")
    k[3].metric("R²", f"{m['R2']:.4f}")

    groups = sorted(res["forecast"]["grp"].unique(), key=lambda g: (len(str(g)), str(g)))
    pick = st.selectbox("Show", ["All groups (total)"] + groups)
    t_fc, t_val, t_imp = st.tabs(["Forecast", "Validation", "Feature importance"])

    def sel(frame, by="Date", cols=()):
        f = frame if pick.startswith("All") else frame[frame["grp"] == pick]
        return f.groupby(by, as_index=False)[list(cols)].sum()

    with t_fc:
        hist = sel(res["history"], cols=["y"])
        hist = hist[hist["Date"] >= res["last_date"] - pd.Timedelta(days=90)]
        fc = sel(res["forecast"], cols=["Forecast"])
        fig = go.Figure()
        fig.add_scatter(x=hist["Date"], y=hist["y"], name="Actual (last 90 days)")
        fig.add_scatter(x=fc["Date"], y=fc["Forecast"], name="Forecast", line=dict(dash="dash"))
        st.plotly_chart(fig, width="stretch")
        out = res["forecast"].copy()
        out["Forecast"] = out["Forecast"].round(2)
        st.dataframe(out if pick.startswith("All") else out[out["grp"] == pick],
                     width="stretch", hide_index=True)
        st.download_button("⬇️ Download all forecasts (CSV)", out.to_csv(index=False).encode(),
                           "forecast.csv", "text/csv")
    with t_val:
        v = sel(res["valid"], cols=["y", "Predicted"])
        fig = go.Figure()
        fig.add_scatter(x=v["Date"], y=v["y"], name="Actual")
        fig.add_scatter(x=v["Date"], y=v["Predicted"], name="Predicted", line=dict(dash="dash"))
        st.plotly_chart(fig, width="stretch")
        st.caption("Naive baseline = value from the same weekday one horizon earlier (or the group mean).")
        st.dataframe(pd.DataFrame(res["scores"]).T.rename(index={"model": "LightGBM", "naive_baseline": "Naive baseline"}),
                     width="stretch")
    with t_imp:
        imp = res["importance"].head(20).sort_values("Importance")
        st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", height=550), width="stretch")


def page_explorer() -> None:
    st.title("📊 Data Explorer")
    train = load_train()
    train = train[train["Open"] == 1]

    f1, f2 = st.columns(2)
    types = f1.multiselect("Store type", sorted(train["StoreType"].unique()),
                           default=sorted(train["StoreType"].unique()))
    assort = f2.multiselect("Assortment", sorted(train["Assortment"].unique()),
                            default=sorted(train["Assortment"].unique()))
    df = train[train["StoreType"].isin(types) & train["Assortment"].isin(assort)]
    if df.empty:
        st.warning("No data for the selected filters.")
        return

    c1, c2 = st.columns(2)
    dow = df.groupby("DayOfWeek", as_index=False)["Sales"].mean()
    dow["Day"] = dow["DayOfWeek"].map(DAY_NAMES)
    c1.plotly_chart(px.bar(dow, x="Day", y="Sales", title="Average sales by day of week"),
                    width="stretch")
    c1.caption("Sunday is high only because very few stores open that day.")

    promo = df.groupby("Promo", as_index=False)["Sales"].mean()
    promo["Promo"] = promo["Promo"].map({0: "No promo", 1: "Promo"})
    c2.plotly_chart(px.bar(promo, x="Promo", y="Sales", title="Average sales: promo vs no promo"),
                    width="stretch")

    monthly = df.set_index("Date")["Sales"].resample("MS").mean().reset_index()
    st.plotly_chart(px.line(monthly, x="Date", y="Sales", title="Average sales per open day (monthly)"),
                    width="stretch")

    c3, c4 = st.columns(2)
    stype = df.groupby("StoreType", as_index=False)["Sales"].mean()
    c3.plotly_chart(px.bar(stype, x="StoreType", y="Sales", title="Average sales by store type"),
                    width="stretch")
    c4.plotly_chart(px.histogram(df.sample(min(len(df), 100_000), random_state=1), x="Sales",
                                 nbins=60, title="Sales distribution (sample)"),
                    width="stretch")


def page_forecast() -> None:
    st.title("🔮 Sales Forecast")
    test = load_test_features()
    train = load_train()

    with st.spinner("Loading model (first run may train it, ~1–2 min)..."):
        bundle = load_model()

    tab_store, tab_all = st.tabs(["Single store", "All stores"])

    with tab_store:
        c1, c2 = st.columns([1, 2])
        store_id = c1.selectbox("Store", sorted(test["Store"].unique()))
        dmin, dmax = test["Date"].min().date(), test["Date"].max().date()
        date_range = c2.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
        if len(date_range) != 2:
            st.info("Pick both a start and an end date.")
            return

        st.markdown("**What-if scenario**")
        w1, w2 = st.columns(2)
        promo_mode = w1.radio("Promo", ["As scheduled", "Force ON", "Force OFF"], horizontal=True)
        holiday_mode = w2.radio("School holiday", ["As scheduled", "Force ON", "Force OFF"], horizontal=True)

        df = test[(test["Store"] == store_id)
                  & (test["Date"].dt.date >= date_range[0])
                  & (test["Date"].dt.date <= date_range[1])].copy()
        if promo_mode != "As scheduled":
            df["Promo"] = int(promo_mode == "Force ON")
        if holiday_mode != "As scheduled":
            df["SchoolHoliday"] = int(holiday_mode == "Force ON")
        df["PredictedSales"] = predict(bundle, df)

        base = test[test["Store"] == store_id].loc[df.index].copy()
        base["PredictedSales"] = predict(bundle, base)
        delta = df["PredictedSales"].sum() - base["PredictedSales"].sum()

        k1, k2, k3 = st.columns(3)
        k1.metric("Total predicted sales", f"{df['PredictedSales'].sum():,.0f}",
                  delta=f"{delta:+,.0f} vs schedule" if abs(delta) > 0.5 else None)
        open_days = df[df["Open"] == 1]
        k2.metric("Open days", f"{len(open_days)}")
        k3.metric("Avg per open day", f"{open_days['PredictedSales'].mean():,.0f}" if len(open_days) else "–")

        hist = train[(train["Store"] == store_id) & (train["Date"] >= train["Date"].max() - pd.Timedelta(days=90))]
        fig = go.Figure()
        fig.add_scatter(x=hist["Date"], y=hist["Sales"], name="Actual (last 90 days)")
        fig.add_scatter(x=df["Date"], y=df["PredictedSales"], name="Forecast", line=dict(dash="dash"))
        fig.update_layout(title=f"Store {store_id}: history and forecast", yaxis_title="Sales")
        st.plotly_chart(fig, width="stretch")

        out = df[["Date", "DayOfWeek", "Open", "Promo", "SchoolHoliday", "PredictedSales"]].copy()
        out["PredictedSales"] = out["PredictedSales"].round(0)
        st.dataframe(out, width="stretch", hide_index=True)
        st.download_button("⬇️ Download forecast (CSV)", out.to_csv(index=False).encode(),
                           f"store_{store_id}_forecast.csv", "text/csv")

    with tab_all:
        full = test.copy()
        full["PredictedSales"] = predict(bundle, full)
        daily = full.groupby("Date", as_index=False)["PredictedSales"].sum()
        st.plotly_chart(px.line(daily, x="Date", y="PredictedSales",
                                title="Predicted total daily sales, all stores"),
                        width="stretch")
        top = (full.groupby("Store", as_index=False)["PredictedSales"].sum()
               .nlargest(15, "PredictedSales"))
        top["Store"] = top["Store"].astype(str)
        st.plotly_chart(px.bar(top, x="Store", y="PredictedSales", title="Top 15 stores by predicted sales"),
                        width="stretch")
        sub = full[["Id", "PredictedSales"]].rename(columns={"PredictedSales": "Sales"}).sort_values("Id")
        st.download_button("⬇️ Download Kaggle-format submission", sub.to_csv(index=False).encode(),
                           "test_predictions.csv", "text/csv")


def page_model() -> None:
    st.title("🏆 Model Performance")
    st.caption("Chronological holdout: 2015-06-14 → 2015-07-31 (53,520 rows). Lower RMSPE is better.")
    st.dataframe(MODEL_RESULTS, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(MODEL_RESULTS, x="Model", y="RMSPE", title="RMSPE by model (lower is better)"),
                    width="stretch")
    c2.plotly_chart(px.bar(MODEL_RESULTS, x="Model", y="R2", title="R² by model (higher is better)"),
                    width="stretch")

    st.subheader("Feature importance (selected model)")
    bundle = load_model()
    model = bundle["model"]
    if hasattr(model, "feature_importances_"):
        imp = (pd.DataFrame({"Feature": bundle["features"], "Importance": model.feature_importances_})
               .nlargest(20, "Importance").sort_values("Importance"))
        st.plotly_chart(px.bar(imp, x="Importance", y="Feature", orientation="h", height=550),
                        width="stretch")

    st.info("The forecast uses 49-day minimum sales lags, so it never uses information that "
            "would be unavailable at prediction time. `Customers` is not used as a predictor.")


PAGES = {
    "🏠 Overview": page_overview,
    "📤 Any Dataset": page_any_dataset,
    "📊 Data Explorer": page_explorer,
    "🔮 Forecast": page_forecast,
    "🏆 Model Performance": page_model,
}

st.sidebar.title("Navigation")
choice = st.sidebar.radio("Go to", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
