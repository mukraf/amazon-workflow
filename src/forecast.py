"""Daily volume forecasts with quantiles, plus rolling-origin backtesting.

Models
- seasonal_naive : same day last week (falls back to two weeks back if that day was closed)
- ets            : Holt-Winters, damped additive trend, additive weekly seasonality
- lgbm           : LightGBM quantile regression on log(units / trailing 28-day level), conformalized
- ensemble       : mean of the ets and lgbm quantiles (the production model)

All models forecast a direct 7-day horizon from a Monday origin using only data before the
origin. Every feature uses lags of 7 days or more, so no recursion is needed.
Quantiles for the two baselines come from their own historical error distribution
(trailing 26 weeks); LightGBM fits one model per quantile.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import RESULTS, TEST_END, TEST_START
from .data import planned_open

QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.9)
QCOLS = [f"q{int(q*100)}" for q in QUANTILES]
MODELS = ("seasonal_naive", "ets", "lgbm", "ensemble")
PRODUCTION_MODEL = "ensemble"   # mean of ETS and LightGBM quantiles: best WAPE and P90 pinball in backtest
HORIZON = 7
CALIB_DAYS = 182
BACKTEST_FILE = RESULTS / "backtest_forecasts.parquet"


# --------------------------------------------------------------------------- features
def _days_to_xmas(idx: pd.DatetimeIndex) -> np.ndarray:
    xmas = pd.to_datetime([f"{y}-12-25" for y in idx.year])
    d = (xmas - idx).days.to_numpy()
    nxt = (pd.to_datetime([f"{y+1}-12-25" for y in idx.year]) - idx).days.to_numpy()
    return np.where(d < 0, nxt, d)


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Feature table indexed by date. Every feature for day d uses data from d-7 or earlier."""
    u = daily["units"].where(daily["open"])          # closed days -> NaN for lag stats
    tot = daily["units"]                              # closed days -> 0 for volume windows
    f = pd.DataFrame(index=daily.index)
    f["dow"] = daily.index.day_of_week
    f["doy"] = daily.index.day_of_year
    f["days_to_xmas"] = _days_to_xmas(daily.index)
    for k in (7, 14, 21, 28):
        f[f"lag{k}"] = u.shift(k)
    f["lag_same_dow_mean"] = f[["lag7", "lag14", "lag21", "lag28"]].mean(axis=1)
    f["roll7_l7"] = tot.shift(7).rolling(7, min_periods=7).mean()
    f["roll28_l7"] = tot.shift(7).rolling(28, min_periods=21).mean()
    f["lag364"] = u.shift(364)
    f["roll28_l364"] = tot.shift(350).rolling(28, min_periods=21).mean()   # window centered on d-364
    f["roll28_l371"] = tot.shift(371).rolling(28, min_periods=21).mean()
    f["yoy_growth"] = f["roll28_l7"] / f["roll28_l371"]
    # Level-free versions: everything relative to the recent 28-day level (the model's target scale)
    lvl = f["roll28_l7"]
    for k in (7, 14, 21, 28):
        f[f"rel_lag{k}"] = f[f"lag{k}"] / lvl
    f["rel_same_dow"] = f["lag_same_dow_mean"] / lvl
    f["rel_roll7"] = f["roll7_l7"] / lvl
    f["ly_ramp"] = f["roll28_l364"] / f["roll28_l371"]      # how much volume grew over this week last year
    f["ly_rel_day"] = f["lag364"] / f["roll28_l371"]         # last year's same day vs last year's level
    f["open"] = daily["open"].astype(int)
    return f


FEATURES = ["dow", "doy", "days_to_xmas", "rel_lag7", "rel_lag14", "rel_lag21", "rel_lag28",
            "rel_same_dow", "rel_roll7", "yoy_growth", "ly_ramp", "ly_rel_day"]
LEVEL = "roll28_l7"


# --------------------------------------------------------------------------- models
def _naive_point(daily: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Same weekday last week; if that day was closed, the most recent open same weekday (up to 4 weeks)."""
    u = daily["units"].where(daily["open"])
    p = np.full(len(dates), np.nan)
    for k in (28, 21, 14, 7):                       # later (more recent) lags overwrite earlier ones
        v = u.reindex(dates - pd.Timedelta(days=k)).to_numpy()
        p = np.where(np.isnan(v), p, v)
    return pd.Series(p, index=dates)


def forecast_seasonal_naive(daily: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    dates = pd.date_range(origin, periods=HORIZON)
    point = _naive_point(daily, dates)
    hist = daily[daily.index < origin]
    hdates = hist.index[hist["open"]][-CALIB_DAYS:]
    ratio = (hist.loc[hdates, "units"] / _naive_point(hist, hdates)).dropna()
    out = pd.DataFrame(index=dates)
    out["q50"] = point
    for q, c in zip(QUANTILES[1:], QCOLS[1:]):
        out[c] = point * max(float(ratio.quantile(q)), 1.0)
    return out


def forecast_ets(daily: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    hist = daily[daily.index < origin]
    y = hist["units"].copy()
    # Impute unplanned closures (holidays) with last week's value so they don't distort the level;
    # routine Saturday closures stay at zero, which the weekly seasonality learns.
    holiday = (~hist["open"]) & (hist["dow"] != 5)
    for d in y.index[holiday]:
        prev = d - pd.Timedelta(days=7)
        while prev in y.index and not hist.at[prev, "open"] and prev > y.index[0]:
            prev -= pd.Timedelta(days=7)
        y.at[d] = y.get(prev, y.mean())
    y = y.iloc[-728:].asfreq("D")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=7, initialization_method="estimated").fit()
    dates = pd.date_range(origin, periods=HORIZON)
    point = pd.Series(np.clip(model.forecast(HORIZON).to_numpy(), 0, None), index=dates)
    resid = (y - model.fittedvalues)[hist["open"].reindex(y.index).fillna(False).to_numpy()].iloc[-CALIB_DAYS:]
    out = pd.DataFrame(index=dates)
    out["q50"] = point
    for q, c in zip(QUANTILES[1:], QCOLS[1:]):
        out[c] = point + max(float(resid.quantile(q)), 0.0)
    return out


LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


CONFORMAL_WEEKS = 12


def _fit_predict_lgbm(feats: pd.DataFrame, daily: pd.DataFrame, cutoff: pd.Timestamp,
                      X: pd.DataFrame, q: float, seed: int) -> np.ndarray:
    """Train a quantile model on open days before `cutoff`; return log-relative predictions for X."""
    train = feats[(feats.index < cutoff) & (feats["open"] == 1)].dropna(subset=["rel_same_dow", LEVEL])
    ytr = np.log(daily.loc[train.index, "units"] / train[LEVEL])
    m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, **LGB_PARAMS)
    m.fit(train[FEATURES], ytr)
    return m.predict(X)


def forecast_lgbm(daily: pd.DataFrame, origin: pd.Timestamp, feats: pd.DataFrame | None = None,
                  seed: int = 0, conformal: bool = True) -> pd.DataFrame:
    """LightGBM quantile forecast with conformalized quantile regression (CQR).

    Target: log(units / recent 28-day level). Quantile loss is invariant to this monotone
    transform, so exp(pred) * level is still the requested quantile of units, and the model
    never has to extrapolate a level it has not seen (the autumn ramp).

    CQR: a second model trained on data before (origin - 12 weeks) predicts the 12 weeks just
    before the origin; the q-th quantile of its log errors shifts each quantile so its recent
    empirical coverage is q. Only data before the origin is used.
    """
    feats = make_features(daily) if feats is None else feats
    dates = pd.date_range(origin, periods=HORIZON)
    X = feats.loc[dates, FEATURES]
    level = feats.loc[dates, LEVEL].to_numpy()
    cal_start = origin - pd.Timedelta(weeks=CONFORMAL_WEEKS)
    cal = feats[(feats.index >= cal_start) & (feats.index < origin) & (feats["open"] == 1)].dropna(subset=[LEVEL])
    ycal = np.log(daily.loc[cal.index, "units"] / cal[LEVEL]).to_numpy()
    out = pd.DataFrame(index=dates)
    for q, c in zip(QUANTILES, QCOLS):
        pred = _fit_predict_lgbm(feats, daily, origin, X, q, seed)
        if conformal and len(cal) >= 20:
            scores = ycal - _fit_predict_lgbm(feats, daily, cal_start, cal[FEATURES], q, seed)
            pred = pred + float(np.quantile(scores, q))
        out[c] = np.exp(pred) * level
    # enforce non-crossing quantiles
    out[QCOLS] = np.maximum.accumulate(out[QCOLS].to_numpy(), axis=1)
    return out


def forecast(daily: pd.DataFrame, origin, model: str = "lgbm", feats: pd.DataFrame | None = None) -> pd.DataFrame:
    origin = pd.Timestamp(origin)
    if model == "seasonal_naive":
        out = forecast_seasonal_naive(daily, origin)
    elif model == "ets":
        out = forecast_ets(daily, origin)
    elif model == "lgbm":
        out = forecast_lgbm(daily, origin, feats)
    elif model == "ensemble":
        out = (forecast_ets(daily, origin) + forecast_lgbm(daily, origin, feats)) / 2
    else:
        raise ValueError(model)
    # Closures come from the site calendar (known in advance), never from realized volume.
    is_open = planned_open(out.index).to_numpy()
    bad = out.loc[is_open, QCOLS].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{model} produced NaN forecasts for open days {list(out.index[is_open][bad.to_numpy()].date)}")
    out.loc[~is_open, QCOLS] = 0.0
    out["planned_open"] = is_open
    out.index.name = "date"
    return out


# --------------------------------------------------------------------------- backtest
def origins(start: str = TEST_START, end: str = TEST_END) -> list[pd.Timestamp]:
    last = pd.Timestamp(end) - pd.Timedelta(days=HORIZON - 1)
    return list(pd.date_range(start, last, freq="W-MON"))


def backtest(daily: pd.DataFrame, models=MODELS, start: str = TEST_START, end: str = TEST_END) -> pd.DataFrame:
    feats = make_features(daily)
    rows = []
    for o in origins(start, end):
        cache = {}
        for m in models:
            if m == "ensemble" and {"ets", "lgbm"} <= cache.keys():
                f = cache["ets"].copy()                     # identical to forecast(..., "ensemble")
                f[QCOLS] = (cache["ets"][QCOLS] + cache["lgbm"][QCOLS]) / 2
            else:
                f = forecast(daily, o, m, feats)
            cache[m] = f
            f = f.reset_index()
            f["origin"], f["model"] = o, m
            rows.append(f)
    bt = pd.concat(rows, ignore_index=True)
    bt["actual"] = daily["units"].reindex(bt["date"]).to_numpy()
    bt["open"] = daily["open"].reindex(bt["date"]).to_numpy()
    bt["h"] = (bt["date"] - bt["origin"]).dt.days + 1
    return bt


def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / y.sum())


def pinball(y, yhat, q: float) -> float:
    d = np.asarray(y, float) - np.asarray(yhat, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def metrics(bt: pd.DataFrame, by: str | list[str] = "model") -> pd.DataFrame:
    o = bt[bt["open"]]
    def agg(g):
        return pd.Series({
            "WAPE": wape(g["actual"], g["q50"]),
            "MAPE": float(np.mean(np.abs(g["actual"] - g["q50"]) / g["actual"])),
            "bias": float((g["q50"].sum() - g["actual"].sum()) / g["actual"].sum()),
            "P90 coverage": float((g["actual"] <= g["q90"]).mean()),
            "pinball P90": pinball(g["actual"], g["q90"], 0.9),
            "days": len(g),
        })
    return o.groupby(by).apply(agg, include_groups=False)


if __name__ == "__main__":
    from .data import load_daily
    RESULTS.mkdir(exist_ok=True)
    daily = load_daily()
    bt = backtest(daily)
    bt.to_parquet(BACKTEST_FILE)
    pd.set_option("display.width", 140)
    print(metrics(bt).round(3))
