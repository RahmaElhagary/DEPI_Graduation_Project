"""Dataset-agnostic daily forecasting engine (used by the Streamlit UI).

Given any table with a date column and a numeric target (optionally a group
column such as a store id and extra known-in-advance columns such as promo
flags), it builds leakage-safe features, validates chronologically, and
forecasts the next `horizon` days.

Leakage control: every target-derived feature uses a lag of at least
`horizon` days, so the same features are available when forecasting the
future (no recursive prediction needed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

SUPPORTED = (".csv", ".parquet", ".xlsx", ".xls")


@dataclass
class ForecastConfig:
    date_col: str
    target_col: str
    group_col: str | None = None
    extra_cols: list[str] = field(default_factory=list)
    flag_col: str | None = None          # predictions forced to 0 where this == 0
    horizon: int = 28
    max_history_days: int = 365
    log_target: bool = False
    n_estimators: int = 300


def read_table(file) -> pd.DataFrame:
    """Read csv / parquet / excel from a path or an uploaded file object."""
    name = str(getattr(file, "name", file)).lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    if name.endswith(".csv"):
        return pd.read_csv(file)
    raise ValueError(f"Unsupported file type. Use one of: {', '.join(SUPPORTED)}")


def rmspe(actual: np.ndarray, pred: np.ndarray) -> float:
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean(((actual[mask] - pred[mask]) / actual[mask]) ** 2)))


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = actual - pred
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "RMSPE": rmspe(actual, pred),
        "R2": float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan"),
    }


# --------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------
def _parse_dates(col: pd.Series) -> pd.Series:
    """Parse dates, auto-detecting day-first (dd/mm/yyyy) vs month-first formats."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col.dt.normalize()
    month_first = pd.to_datetime(col, errors="coerce")
    day_first = pd.to_datetime(col, errors="coerce", dayfirst=True)

    def density(parsed: pd.Series) -> float:  # daily data -> unique dates fill the span
        valid = parsed.dropna()
        if valid.empty:
            return -1.0
        return valid.nunique() / ((valid.max() - valid.min()).days + 1) - 10 * parsed.isna().mean()

    best = day_first if density(day_first) > density(month_first) else month_first
    return best.dt.normalize()


def _clean(df: pd.DataFrame, cfg: ForecastConfig, with_target: bool) -> pd.DataFrame:
    cols = [cfg.date_col] + ([cfg.target_col] if with_target else [])
    if cfg.group_col:
        cols.append(cfg.group_col)
    cols += [c for c in cfg.extra_cols if c not in cols]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    out = df[cols].copy()
    out["Date"] = _parse_dates(out[cfg.date_col])
    out = out.dropna(subset=["Date"])
    out["grp"] = out[cfg.group_col].astype(str) if cfg.group_col else "all"
    if with_target:
        out["y"] = pd.to_numeric(out[cfg.target_col], errors="coerce")
    for c in cfg.extra_cols:
        out[f"x_{c}"] = out[c]
    keep = ["grp", "Date"] + (["y"] if with_target else []) + [f"x_{c}" for c in cfg.extra_cols]
    out = out[keep]
    agg = {c: "first" for c in keep if c not in ("grp", "Date")}
    if with_target:
        agg["y"] = "sum"  # several rows per day (e.g. transactions) -> daily total
    return out.groupby(["grp", "Date"], as_index=False).agg(agg)


def _lags(horizon: int) -> list[int]:
    week = math.ceil(horizon / 7) * 7  # smallest weekday-aligned lag >= horizon
    return sorted({horizon, week, week + 7, week + 14})


def build_grid(hist: pd.DataFrame, future: pd.DataFrame | None, cfg: ForecastConfig):
    """Dense (group x day) grid covering history and the forecast window."""
    last = hist["Date"].max()
    horizon = cfg.horizon
    if future is not None and len(future):
        fut = future[future["Date"] > last]
        fut = fut[fut["grp"].isin(hist["grp"].unique())]
        if len(fut):
            horizon = (fut["Date"].max() - last).days
    else:
        fut = None
    end = last + pd.Timedelta(days=horizon)
    dates = pd.date_range(hist["Date"].min(), end, freq="D")
    groups = np.sort(hist["grp"].unique())
    grid = pd.MultiIndex.from_product([groups, dates], names=["grp", "Date"]).to_frame(index=False)
    xcols = [f"x_{c}" for c in cfg.extra_cols]

    grid = grid.merge(hist[["grp", "Date", "y"]], on=["grp", "Date"], how="left")
    if xcols:
        ext = hist[["grp", "Date"] + xcols]
        if fut is not None:
            ext = pd.concat([ext, fut[["grp", "Date"] + xcols]], ignore_index=True)
        ext = ext.drop_duplicates(["grp", "Date"], keep="first")
        grid = grid.merge(ext, on=["grp", "Date"], how="left")
        if fut is None:  # no future covariates: repeat the last week's pattern
            grid["dow"] = grid["Date"].dt.dayofweek
            last7 = hist[hist["Date"] > last - pd.Timedelta(days=7)].copy()
            last7["dow"] = last7["Date"].dt.dayofweek
            last7 = last7.drop_duplicates(["grp", "dow"], keep="last")[["grp", "dow"] + xcols]
            fill = grid[["grp", "dow"]].merge(last7, on=["grp", "dow"], how="left")
            is_future = (grid["Date"] > last).to_numpy()
            for c in xcols:
                grid.loc[is_future, c] = fill.loc[is_future, c].to_numpy()
            grid = grid.drop(columns="dow")
        for c in xcols:  # non-numeric -> integer codes
            if not pd.api.types.is_numeric_dtype(grid[c]) or grid[c].dtype == bool:
                codes = pd.Categorical(grid[c].astype(str).where(grid[c].notna())).codes
                grid[c] = np.where(codes < 0, np.nan, codes).astype(float)
            else:
                grid[c] = grid[c].astype(float)
    return grid.sort_values(["grp", "Date"]).reset_index(drop=True), last, horizon


def add_features(grid: pd.DataFrame, horizon: int, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """Calendar + lag/rolling + group-level features. Group stats use data <= cutoff."""
    g = grid.copy()
    d = g["Date"]
    g["dow"] = d.dt.dayofweek
    g["month"] = d.dt.month
    g["day"] = d.dt.day
    g["doy"] = d.dt.dayofyear
    g["week"] = d.dt.isocalendar().week.astype(int)
    g["quarter"] = d.dt.quarter
    g["is_weekend"] = (g["dow"] >= 5).astype(int)
    g["days_to_month_end"] = d.dt.days_in_month - g["day"]
    g["is_month_start"] = (g["day"] <= 5).astype(int)
    g["is_month_end"] = (g["days_to_month_end"] <= 4).astype(int)
    for name, period, col in (("dow", 7, "dow"), ("month", 12, "month"), ("doy", 365.25, "doy")):
        g[f"{name}_sin"] = np.sin(2 * np.pi * g[col] / period)
        g[f"{name}_cos"] = np.cos(2 * np.pi * g[col] / period)

    by_grp = g.groupby("grp", sort=False)["y"]
    lag_cols = []
    for k in _lags(horizon):
        g[f"lag_{k}"] = by_grp.shift(k)
        lag_cols.append(f"lag_{k}")
    shifted = by_grp.shift(horizon)
    roll = shifted.groupby(g["grp"], sort=False)
    g["roll_mean_28"] = roll.rolling(28, min_periods=7).mean().reset_index(level=0, drop=True)
    g["roll_std_28"] = roll.rolling(28, min_periods=7).std().reset_index(level=0, drop=True)
    g["roll_mean_7"] = roll.rolling(7, min_periods=3).mean().reset_index(level=0, drop=True)

    known = g[(g["Date"] <= cutoff) & g["y"].notna()]
    stats = known.groupby("grp")["y"].agg(grp_mean="mean", grp_median="median").reset_index()
    dstats = known.groupby(["grp", "dow"])["y"].mean().rename("grp_dow_mean").reset_index()
    g = g.merge(stats, on="grp", how="left").merge(dstats, on=["grp", "dow"], how="left")
    g["grp_code"] = pd.factorize(g["grp"])[0]

    xcols = [c for c in g.columns if c.startswith("x_")]
    features = (
        ["dow", "month", "day", "doy", "week", "quarter", "is_weekend", "days_to_month_end",
         "is_month_start", "is_month_end", "dow_sin", "dow_cos", "month_sin", "month_cos",
         "doy_sin", "doy_cos", "roll_mean_28", "roll_std_28", "roll_mean_7",
         "grp_mean", "grp_median", "grp_dow_mean", "grp_code"]
        + lag_cols + xcols
    )
    return g, features


def _make_model(cfg: ForecastConfig) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression", n_estimators=cfg.n_estimators, learning_rate=0.05,
        num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=1.0, n_jobs=-1, random_state=42, verbosity=-1,
    )


def _fit_predict(model, train, targets, test, features, cfg, nonneg):
    y = np.log1p(train["y"].clip(lower=0)) if (cfg.log_target and nonneg) else train["y"]
    model.fit(train[features], y)
    pred = model.predict(test[features])
    if cfg.log_target and nonneg:
        pred = np.expm1(pred)
    return np.maximum(pred, 0) if nonneg else pred


def _apply_flag(df: pd.DataFrame, pred: np.ndarray, cfg: ForecastConfig) -> np.ndarray:
    if cfg.flag_col:
        flag = df[f"x_{cfg.flag_col}"].to_numpy()
        pred = np.where(flag == 0, 0, pred)
    return pred


def run_forecast(df: pd.DataFrame, cfg: ForecastConfig, future_df: pd.DataFrame | None = None) -> dict:
    """Validate on the last `horizon` days, refit on everything, forecast ahead."""
    hist = _clean(df, cfg, with_target=True).dropna(subset=["y"])
    if hist.empty:
        raise ValueError("No valid rows: check the date and target columns.")
    gaps = hist.drop_duplicates("Date")["Date"].sort_values().diff().dt.days.dropna()
    if len(gaps) and gaps.median() > 1.5:
        raise ValueError("Data looks weekly/monthly. Only daily (or finer) data is supported.")
    last = hist["Date"].max()
    hist = hist[hist["Date"] >= last - pd.Timedelta(days=cfg.max_history_days)]
    future = _clean(future_df, cfg, with_target=False) if future_df is not None else None

    grid, last, horizon = build_grid(hist, future, cfg)
    cfg.horizon = horizon
    span = (last - hist["Date"].min()).days + 1
    if span < horizon + max(_lags(horizon)) + 28:
        raise ValueError(
            f"Not enough history: need > {horizon + max(_lags(horizon)) + 28} days for a "
            f"{horizon}-day horizon, found {span}. Shorten the horizon or add more history."
        )
    nonneg = bool((hist["y"] >= 0).all())
    val_start = last - pd.Timedelta(days=horizon - 1)

    # 1) chronological validation (group stats only from the pre-validation period)
    gv, features = add_features(grid, horizon, cutoff=val_start - pd.Timedelta(days=1))
    train = gv[(gv["Date"] < val_start) & gv["y"].notna()]
    valid = gv[(gv["Date"] >= val_start) & (gv["Date"] <= last) & gv["y"].notna()].copy()
    val_model = _make_model(cfg)
    valid["Predicted"] = _apply_flag(valid, _fit_predict(val_model, train, None, valid, features, cfg, nonneg), cfg)
    base_col = f"lag_{math.ceil(horizon / 7) * 7}"
    base = valid[base_col].fillna(valid["grp_mean"]).to_numpy()
    scores = {
        "model": metrics(valid["y"].to_numpy(), valid["Predicted"].to_numpy()),
        "naive_baseline": metrics(valid["y"].to_numpy(), base),
    }

    # 2) refit on all labeled rows and forecast the future window
    gf, _ = add_features(grid, horizon, cutoff=last)
    train_all = gf[(gf["Date"] <= last) & gf["y"].notna()]
    future_rows = gf[gf["Date"] > last].copy()
    if future is not None:
        keys = future[["grp", "Date"]].drop_duplicates()
        future_rows = future_rows.merge(keys, on=["grp", "Date"], how="inner")
    final_model = _make_model(cfg)
    future_rows["Forecast"] = _apply_flag(
        future_rows, _fit_predict(final_model, train_all, None, future_rows, features, cfg, nonneg), cfg
    )
    importance = (pd.DataFrame({"Feature": features, "Importance": final_model.feature_importances_})
                  .sort_values("Importance", ascending=False))
    return {
        "scores": scores,
        "valid": valid[["grp", "Date", "y", "Predicted"]],
        "forecast": future_rows[["grp", "Date", "Forecast"]].reset_index(drop=True),
        "history": hist[["grp", "Date", "y"]],
        "importance": importance,
        "horizon": horizon,
        "last_date": last,
        "val_start": val_start,
        "n_groups": int(hist["grp"].nunique()),
        "n_features": len(features),
        "used_future_file": future is not None,
        "log_target": bool(cfg.log_target and nonneg),
    }
