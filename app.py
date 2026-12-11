"""Rossmann Sales Forecasting: Streamlit UI.

Run from the project root:  streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
CLEANED = ROOT / "data" / "cleaned"
PROCESSED = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
IDENTIFIERS = {"Store", "Date"}

# Holdout results from reports/model_training_evaluation_report.md
MODEL_RESULTS = pd.DataFrame(
    {
        "Model": ["LightGBM", "XGBoost", "Random Forest", "HistGradientBoosting",
                  "Ridge", "Linear Regression", "Dummy Baseline"],
        "MAE": [596.68, 597.04, 616.51, 627.58, 926.87, 958.71, 2834.90],
        "RMSE": [907.27, 901.82, 930.78, 948.56, 1345.00, 1392.17, 3818.97],
        "RMSPE": [0.1433, 0.1443, 0.1486, 0.1542, 0.2116, 0.2150, 0.4457],
        "R2": [0.9430, 0.9437, 0.9400, 0.9377, 0.8748, 0.8658, -0.0096],
    }
)

st.set_page_config(page_title="Rossmann Sales Forecasting", page_icon="📈", layout="wide")

PALETTE = ["#4C9BE8", "#F2A541", "#5CC8A1", "#E4572E", "#A78BFA"]
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    h1 {font-weight: 700; letter-spacing: -0.5px;}
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.10); border: 1px solid rgba(128,128,128,0.25);
        border-radius: 14px; padding: 14px 18px;
    }
    div[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.75;}
    div[data-testid="stMetricValue"] {font-size: 1.8rem; font-weight: 700;}
    .stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 600;}
    div[data-testid="stPlotlyChart"] {
        border: 1px solid rgba(128,128,128,0.25); border-radius: 14px; padding: 6px;
    }
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


def style(fig: go.Figure, title: str | None = None) -> go.Figure:
    """Apply one consistent look to every chart."""
    fig.update_layout(
        colorway=PALETTE, title=title if title is not None else fig.layout.title.text,
        margin=dict(t=80, l=10, r=10, b=10), hovermode="x unified",
        legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom"),
    )
    return fig


# ------------------------------- data / model -------------------------------
@st.cache_data(show_spinner=False)
def load_train() -> pd.DataFrame:
    return pd.read_parquet(CLEANED / "train_cleaned.parquet")


@st.cache_data(show_spinner=False)
def load_future() -> pd.DataFrame:
    return pd.read_parquet(CLEANED / "test_cleaned.parquet")


@st.cache_data(show_spinner=False)
def load_test_features() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "test_processed.parquet")


@st.cache_resource(show_spinner=False)
def load_model() -> dict:
    """Load the saved model, or train the selected LightGBM config if missing."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    from lightgbm import LGBMRegressor

    full = pd.read_parquet(PROCESSED / "train_processed.parquet")
    features = [c for c in full.columns if c not in IDENTIFIERS | {"Sales", "Id"}]
    model = LGBMRegressor(
        objective="regression", n_estimators=200, learning_rate=0.05, num_leaves=63,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        n_jobs=-1, random_state=42, verbosity=-1,
    )
    model.fit(full[features], full["Sales"].to_numpy(dtype=np.float32))
    bundle = {"model": model, "features": features, "model_name": "lightgbm"}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def predict(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    preds = np.maximum(bundle["model"].predict(df[bundle["features"]]), 0)
    return np.where(df["Open"].to_numpy() == 0, 0, preds)  # closed store => 0 sales


# ---------------------------------- pages -----------------------------------
def page_overview() -> None:
    st.title("📈 Retail Demand Forecasting")
    st.caption("Rossmann Store Sales")
    train, future = load_train(), load_future()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stores", f"{train['Store'].nunique():,}")
    c2.metric("Training days", f"{train['Date'].nunique():,}")
    c3.metric("Best model", "LightGBM")
    c4.metric("R² (holdout)", "0.943")
    st.markdown(
        f"**History:** {train['Date'].min():%Y-%m-%d} → {train['Date'].max():%Y-%m-%d}  ·  "
        f"**Forecast window:** {future['Date'].min():%Y-%m-%d} → {future['Date'].max():%Y-%m-%d}"
    )
    daily = train.groupby("Date", as_index=False)["Sales"].sum()
    daily["Sales"] = daily["Sales"].rolling(7, min_periods=1).mean()
    st.plotly_chart(style(px.line(daily, x="Date", y="Sales", title="Total sales, all stores (7-day average)")),
                    width="stretch")


def page_forecast() -> None:
    st.title("🔮 Store Forecast")
    st.caption("Daily sales forecast from our trained LightGBM model.")
    test, train = load_test_features(), load_train()
    with st.spinner("Loading model..."):
        bundle = load_model()

    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 2, 2])
        store_id = c1.selectbox("Store", sorted(test["Store"].unique()))
        dmin, dmax = test["Date"].min().date(), test["Date"].max().date()
        dates = c2.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
        promo = c3.radio("Promo scenario", ["As scheduled", "Force ON", "Force OFF"], horizontal=True)
    if len(dates) != 2:
        st.info("Pick both a start and an end date.")
        return

    base = test[(test["Store"] == store_id)
                & (test["Date"].dt.date >= dates[0]) & (test["Date"].dt.date <= dates[1])].copy()
    base["Predicted"] = predict(bundle, base)
    df = base.copy()
    if promo != "As scheduled":
        df["Promo"] = int(promo == "Force ON")
        df["Predicted"] = predict(bundle, df)

    open_days = df[df["Open"] == 1]
    k1, k2 = st.columns(2)
    delta = df["Predicted"].sum() - base["Predicted"].sum()
    k1.metric("Total predicted sales", f"{df['Predicted'].sum():,.0f}",
              f"{delta:+,.0f} vs schedule" if abs(delta) > 0.5 else None)
    k2.metric("Average per open day", f"{open_days['Predicted'].mean():,.0f}" if len(open_days) else "–")

    hist = train[(train["Store"] == store_id) & (train["Date"] >= train["Date"].max() - pd.Timedelta(days=90))]
    fig = go.Figure()
    fig.add_scatter(x=hist["Date"], y=hist["Sales"], name="Actual (last 90 days)")
    fig.add_scatter(x=df["Date"], y=df["Predicted"], name="Forecast", line=dict(dash="dash"))
    fig.update_layout(yaxis_title="Sales")
    st.plotly_chart(style(fig, f"Store {store_id}"), width="stretch")

    out = df[["Date", "Open", "Promo", "Predicted"]].round(0)
    st.download_button("⬇️ Download forecast (CSV)", out.to_csv(index=False).encode(),
                       f"store_{store_id}_forecast.csv", "text/csv")


def page_model() -> None:
    st.title("🏆 Model Comparison")
    st.caption("Chronological holdout: last 48 days. Lower RMSPE is better.")
    st.dataframe(MODEL_RESULTS, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(style(px.bar(MODEL_RESULTS, x="Model", y="RMSPE", title="RMSPE (lower is better)")),
                    width="stretch")
    bundle = load_model()
    if hasattr(bundle["model"], "feature_importances_"):
        imp = (pd.DataFrame({"Feature": bundle["features"], "Importance": bundle["model"].feature_importances_})
               .nlargest(10, "Importance").sort_values("Importance"))
        c2.plotly_chart(style(px.bar(imp, x="Importance", y="Feature", orientation="h",
                               title="Top 10 features")), width="stretch")


DAY_NAMES = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}


@st.cache_data(show_spinner=False)
def load_open_days() -> pd.DataFrame:
    """Open-day sales joined with store type and assortment (closed days have zero sales)."""
    train = pd.read_parquet(CLEANED / "train_cleaned.parquet")
    store = pd.read_parquet(CLEANED / "store_cleaned.parquet")[["Store", "StoreType", "Assortment"]]
    return train[train["Open"] == 1].merge(store, on="Store", how="left")


def page_statistics() -> None:
    st.title("📊 Sales Statistics")
    st.caption("Open days only. Closed days have zero sales and would distort the averages.")
    df = load_open_days()

    with st.container(border=True):
        f1, f2 = st.columns(2)
        types = sorted(df["StoreType"].astype(str).unique())
        assort = sorted(df["Assortment"].astype(str).unique())
        sel_types = f1.multiselect("Store type", types, default=types)
        sel_assort = f2.multiselect("Assortment", assort, default=assort)
    df = df[df["StoreType"].astype(str).isin(sel_types) & df["Assortment"].astype(str).isin(sel_assort)]
    if df.empty:
        st.warning("No data for the selected filters.")
        return

    promo_avg = df.groupby("Promo")["Sales"].mean()
    lift = promo_avg.get(1, np.nan) / promo_avg.get(0, np.nan) - 1
    k = st.columns(4)
    k[0].metric("Average daily sales", f"{df['Sales'].mean():,.0f}")
    k[1].metric("Median daily sales", f"{df['Sales'].median():,.0f}")
    k[2].metric("Highest daily sales", f"{df['Sales'].max():,.0f}")
    k[3].metric("Promo vs no promo", f"{lift:+.0%}" if pd.notna(lift) else "n/a")

    c1, c2 = st.columns(2)
    dow = df.groupby("DayOfWeek", as_index=False)["Sales"].mean()
    dow["Day"] = dow["DayOfWeek"].map(DAY_NAMES)
    c1.plotly_chart(style(px.bar(dow, x="Day", y="Sales", title="Average sales by day of week")),
                    width="stretch")
    sunday_stores = df.loc[df["DayOfWeek"] == 7, "Store"].nunique()
    c1.caption(f"Sunday: only {sunday_stores} stores open, so it is not comparable with other days.")

    promo = promo_avg.rename(index={0: "No promo", 1: "Promo"}).reset_index()
    c2.plotly_chart(style(px.bar(promo, x="Promo", y="Sales", title="Average sales: promo vs no promo")),
                    width="stretch")
    c2.caption("Descriptive comparison, not a proof that promotions cause the difference.")

    c3, c4 = st.columns(2)
    stype = df.groupby(df["StoreType"].astype(str), as_index=False)["Sales"].mean()
    c3.plotly_chart(style(px.bar(stype, x="StoreType", y="Sales", title="Average sales by store type")),
                    width="stretch")
    c4.plotly_chart(style(px.histogram(df.sample(min(len(df), 100_000), random_state=1), x="Sales",
                                       nbins=60, title="Sales distribution (right-skewed)")),
                    width="stretch")

    monthly = df.set_index("Date")["Sales"].resample("MS").mean().reset_index()
    st.plotly_chart(style(px.line(monthly, x="Date", y="Sales", title="Average sales per open day, by month")),
                    width="stretch")



PAGES = {
    "🏠 Overview": page_overview,
    "📊 Statistics": page_statistics,
    "🏆 Model Comparison": page_model,
    "🔮 Store Forecast": page_forecast,
}
st.sidebar.markdown("### 📈 Rossmann Forecasting")
choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
