"""Turn raw UCI Online Retail II transactions into a daily (and shift-level) workload series.

Workload unit = one item unit that has to be received, picked, packed and shipped.
"""
from __future__ import annotations

import pandas as pd

from .config import (DATA_PROCESSED, DATA_RAW, DAY_SHIFT_LAST_HOUR, LINE_QTY_CAP,
                     NON_PRODUCT_CODES, NON_PRODUCT_PREFIXES)

RAW_FILE = DATA_RAW / "online_retail_ii.parquet"
DAILY_FILE = DATA_PROCESSED / "daily_volume.parquet"
HOURLY_FILE = DATA_PROCESSED / "hourly_volume.parquet"


def clean_lines(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep shippable product lines: no cancellations, returns, fees or postage."""
    df = raw.copy()
    code = df["StockCode"].astype(str).str.upper().str.strip()
    is_cancel = df["Invoice"].astype(str).str.startswith("C")
    non_product = code.isin(NON_PRODUCT_CODES) | code.str.startswith(NON_PRODUCT_PREFIXES)
    keep = ~is_cancel & ~non_product & (df["Quantity"] > 0) & (df["Price"] > 0)
    df = df.loc[keep].copy()
    df["units"] = df["Quantity"].clip(upper=LINE_QTY_CAP)
    df["date"] = df["InvoiceDate"].dt.normalize()
    df["hour"] = df["InvoiceDate"].dt.hour
    return df


def build_daily(lines: pd.DataFrame) -> pd.DataFrame:
    """Daily calendar with units/lines/orders, shift split and an `open` flag."""
    g = lines.groupby("date")
    daily = pd.DataFrame({
        "units": g["units"].sum(),
        "lines": g.size(),
        "orders": g["Invoice"].nunique(),
        "units_day_shift": lines[lines["hour"] <= DAY_SHIFT_LAST_HOUR].groupby("date")["units"].sum(),
    })
    cal = pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date")
    daily = daily.reindex(cal).fillna(0.0)
    daily["open"] = daily["units"] > 0
    daily["dow"] = daily.index.day_of_week
    daily["day_share"] = (daily["units_day_shift"] / daily["units"]).where(daily["open"])
    return daily


def build_hourly(lines: pd.DataFrame) -> pd.DataFrame:
    return (lines.assign(dow=lines["date"].dt.day_of_week)
            .groupby(["date", "dow", "hour"])["units"].sum().reset_index())


def load_daily(rebuild: bool = False) -> pd.DataFrame:
    if DAILY_FILE.exists() and not rebuild:
        return pd.read_parquet(DAILY_FILE)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    lines = clean_lines(pd.read_parquet(RAW_FILE))
    daily = build_daily(lines)
    daily.to_parquet(DAILY_FILE)
    build_hourly(lines).to_parquet(HOURLY_FILE)
    return daily


def load_hourly() -> pd.DataFrame:
    if not HOURLY_FILE.exists():
        load_daily(rebuild=True)
    return pd.read_parquet(HOURLY_FILE)


def day_shift_share(daily: pd.DataFrame, before: pd.Timestamp | str | None = None, weeks: int = 26) -> pd.Series:
    """Share of each weekday's units that arrive during the day shift, from recent history only."""
    hist = daily if before is None else daily[daily.index < pd.Timestamp(before)]
    hist = hist[hist["open"]].tail(weeks * 7)
    s = hist.groupby("dow")["units_day_shift"].sum() / hist.groupby("dow")["units"].sum()
    return s.reindex(range(7)).fillna(s.mean())


if __name__ == "__main__":
    d = load_daily(rebuild=True)
    print(d.describe())
    print(f"open days: {int(d['open'].sum())} of {len(d)}")
