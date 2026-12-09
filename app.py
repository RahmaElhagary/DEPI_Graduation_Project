"""Rossmann Sales Forecasting: simplified Streamlit UI.

Run from the project root:  streamlit run app.py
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
        margin=dict(t=60, l=10, r=10, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0),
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
    st.caption("Rossmann Store Sales · DEPI Graduation Project")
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


def _guess(columns, names, default=0):
    low = {c.lower().replace("_", "").replace(" ", ""): i for i, c in enumerate(columns)}
    return next((low[n] for n in names if n in low), default)


def page_any_dataset() -> None:
    st.title("📤 Forecast Any Dataset")
    st.caption("Upload daily data → the app trains a model, validates it, and forecasts the future.")
    demo = st.radio("Data source", ["Rossmann demo", "Upload my own data"], horizontal=True) == "Rossmann demo"

    future_df, horizon = None, 28
    if demo:
        df, future_df = load_train(), load_future()
        date_col, target_col, group_col = "Date", "Sales", "Store"
        extras = ["Open", "Promo", "StateHoliday", "SchoolHoliday"]
        st.success("Rossmann demo: 1,115 stores · history + known future promos/holidays.")
    else:
        up = st.file_uploader("History file (CSV / Parquet / Excel)", type=["csv", "parquet", "xlsx", "xls"])
        up_future = st.file_uploader("Optional: future file (dates to forecast + known columns)",
                                     type=["csv", "parquet", "xlsx", "xls"])
        if up is None:
            st.info("Upload a file to start.")
            return
        df = read_table(up)
        future_df = read_table(up_future) if up_future is not None else None
        cols = list(df.columns)
        c1, c2, c3 = st.columns(3)
        date_col = c1.selectbox("Date column", cols, index=_guess(cols, ["date", "ds", "day", "datetime"]))
        target_col = c2.selectbox("Target (what to predict)", cols,
                                  index=_guess(cols, ["sales", "y", "target", "revenue", "demand"], min(1, len(cols) - 1)))
        gi = _guess(cols, ["store", "storeid", "item", "sku", "product", "group"], -1)
        group_col = c3.selectbox("Group (optional)", ["— none —"] + cols, index=gi + 1 if gi >= 0 else 0)
        group_col = None if group_col == "— none —" else group_col
        others = [c for c in cols if c not in (date_col, target_col, group_col)]
        extras = st.multiselect("Extra columns known in advance (optional)", others)
        if future_df is None:
            horizon = st.slider("Forecast horizon (days)", 7, 90, 28)
        st.dataframe(df.head(5), width="stretch", hide_index=True)

    if st.button("🚀 Train & Forecast", type="primary"):
        cfg = ForecastConfig(date_col=date_col, target_col=target_col, group_col=group_col,
                             extra_cols=extras, horizon=horizon)
        try:
            with st.spinner("Training and forecasting (about 30–60 seconds)..."):
                st.session_state["gf_result"] = run_forecast(df, cfg, future_df)
        except ValueError as exc:
            st.session_state.pop("gf_result", None)
            st.error(str(exc))
            return

    res = st.session_state.get("gf_result")
    if res is not None:
        show_results(res)


def show_results(res: dict) -> None:
    st.divider()
    m = res["scores"]["model"]
    st.caption(f"Validated on the last {res['horizon']} days "
               f"({res['val_start']:%Y-%m-%d} → {res['last_date']:%Y-%m-%d}) · {res['n_groups']} group(s)")
    k = st.columns(4)
    k[0].metric("RMSPE", f"{m['RMSPE']:.2%}")
    k[1].metric("MAE", f"{m['MAE']:,.0f}")
    k[2].metric("RMSE", f"{m['RMSE']:,.0f}")
    k[3].metric("R²", f"{m['R2']:.3f}")

    groups = sorted(res["forecast"]["grp"].unique(), key=lambda g: (len(str(g)), str(g)))
    pick = st.selectbox("Show", ["All groups (total)"] + groups)

    def agg(frame, cols):
        f = frame if pick.startswith("All") else frame[frame["grp"] == pick]
        return f.groupby("Date", as_index=False)[cols].sum()

    t1, t2 = st.tabs(["Forecast", "Validation"])
    with t1:
        hist = agg(res["history"], ["y"])
        hist = hist[hist["Date"] >= res["last_date"] - pd.Timedelta(days=90)]
        fc = agg(res["forecast"], ["Forecast"])
        fig = go.Figure()
        fig.add_scatter(x=hist["Date"], y=hist["y"], name="Actual (last 90 days)")
        fig.add_scatter(x=fc["Date"], y=fc["Forecast"], name="Forecast", line=dict(dash="dash"))
        st.plotly_chart(style(fig, "Actual vs forecast"), width="stretch")
        out = res["forecast"].round({"Forecast": 2})
        st.download_button("⬇️ Download all forecasts (CSV)", out.to_csv(index=False).encode(),
                           "forecast.csv", "text/csv")
    with t2:
        v = agg(res["valid"], ["y", "Predicted"])
        fig = go.Figure()
        fig.add_scatter(x=v["Date"], y=v["y"], name="Actual")
        fig.add_scatter(x=v["Date"], y=v["Predicted"], name="Predicted", line=dict(dash="dash"))
        st.plotly_chart(style(fig, "Validation: actual vs predicted"), width="stretch")


PAGES = {
    "🏠 Overview": page_overview,
    "🏆 Model Comparison": page_model,
    "🔮 Store Forecast": page_forecast,
    "📤 Any Dataset": page_any_dataset,
}
st.sidebar.markdown("### 📈 Rossmann Forecasting")
st.sidebar.caption("DEPI Graduation Project")
choice = st.sidebar.radio("Navigation", list(PAGES), label_visibility="collapsed")
PAGES[choice]()
