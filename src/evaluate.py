"""Step 6: do forecast-driven plans actually save money against held-out demand?

For every Monday origin in the backtest window and every policy:
  1. build the week's plan from that policy's forecast (data before the origin only),
  2. replay it shift by shift against the actual volume (src.optimize.execute_plan),
  3. carry the actual end-of-week backlog into the next week's plan.

Outputs (results/):
  policy_weeks.parquet     one row per policy x week
  policy_summary.csv       averages per week
  error_cost_curve.csv     synthetic forecast error vs cost (cost of forecast error)
  sensitivity_ot.csv       overtime-cap sweep
  sensitivity_temps.csv    temp-cap sweep
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import DEFAULT_PARAMS, RESULTS, LaborParams
from .data import day_shift_share, load_daily
from .forecast import BACKTEST_FILE, origins, wape
from .optimize import execute_plan, solve_plan

POLICIES = {
    # name: (forecast model, quantile column)
    "Naive: last week's volume": ("seasonal_naive", "q50"),
    "ETS P50": ("ets", "q50"),
    "LightGBM P50": ("lgbm", "q50"),
    "Ensemble P50": ("ensemble", "q50"),
    "Ensemble P60": ("ensemble", "q60"),
    "Ensemble P70": ("ensemble", "q70"),
    "Ensemble P80": ("ensemble", "q80"),
    "Ensemble P90": ("ensemble", "q90"),
    "Naive P90": ("seasonal_naive", "q90"),
    "Oracle (perfect forecast)": ("oracle", "actual"),
}


def _week_inputs(daily, bt, origin, model, qcol):
    dates = pd.date_range(origin, periods=7)
    actual = daily.loc[dates, ["units", "open", "day_share"]].copy()
    actual["day_share"] = actual["day_share"].fillna(0.5)
    if model == "oracle":
        demand = actual.copy()                     # perfect foresight incl. the shift split
        share = None
    else:
        f = bt[(bt["model"] == model) & (bt["origin"] == origin)].set_index("date")
        # plan on the site calendar, not on which days later turned out to have volume
        demand = pd.DataFrame({"units": f.loc[dates, qcol], "open": f.loc[dates, "planned_open"].astype(bool)})
        share = day_shift_share(daily, origin)
    return demand, share, actual


def run_policy(daily, bt, model, qcol, params: LaborParams = DEFAULT_PARAMS, weeks=None,
               name: str = "") -> pd.DataFrame:
    weeks = weeks or origins()
    backlog, rows = {}, []
    for i, o in enumerate(weeks):
        demand, share, actual = _week_inputs(daily, bt, o, model, qcol)
        plan = solve_plan(demand, share if share is not None else 0.5, params, init_backlog=backlog,
                          with_shadow=False)
        ex = execute_plan(plan.plan, actual, params, init_backlog=backlog, terminal=(i == len(weeks) - 1))
        backlog = ex.pop("end_backlog")
        open_ = actual["open"].to_numpy()
        rows.append({"policy": name, "origin": o, **ex,
                     "planned_units": float(demand["units"].sum()), "actual_units": float(actual["units"].sum()),
                     "wape": wape(actual["units"][open_], demand["units"][open_]),
                     "headcount_shifts": int(plan.plan["workers"].sum()), "temp_shifts": int(plan.plan["temps"].sum())})
    return pd.DataFrame(rows)


def summarize(weeks: pd.DataFrame) -> pd.DataFrame:
    g = weeks.groupby("policy", sort=False)
    s = pd.DataFrame({
        "WAPE": g.apply(lambda d: np.average(d["wape"], weights=d["actual_units"]), include_groups=False),
        "cost / week": g["total"].mean(),
        "labor / week": g["labor"].mean(),
        "backlog penalty / week": g["backlog_penalty"].mean() + g["terminal_penalty"].mean(),
        "idle hours / week": g["idle_hours"].mean(),
        "OT hours / week": g["ot_hours"].mean(),
        "late unit-days / week": g["late_units"].mean(),
        "cost per unit": g["total"].sum() / g["actual_units"].sum(),
    })
    base = s.loc["Naive: last week's volume", "cost / week"] if "Naive: last week's volume" in s.index else np.nan
    s["savings vs naive / week"] = base - s["cost / week"]
    if "Naive: last week's volume" in s.index:
        p = paired(weeks, "Naive: last week's volume")
        s["SE of savings"] = p["se"]
        s["weeks cheaper than naive"] = p["wins"]
    return s


def paired(weeks: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Week-by-week paired comparison of every policy against `baseline`: mean saving, its standard
    error over the 31 weeks, and how many weeks the policy was cheaper. Weeks are the unit, so the
    SE reflects week-to-week variation (weeks are not fully independent: backlog carries over)."""
    w = weeks.pivot_table(index="origin", columns="policy", values="total")
    d = w[baseline].to_numpy()[:, None] - w.to_numpy()          # positive = policy cheaper
    n = d.shape[0]
    return pd.DataFrame({"saving": d.mean(0), "se": d.std(0, ddof=1) / np.sqrt(n),
                         "wins": (d > 0).sum(0), "weeks": n}, index=w.columns)


PAIRS = [("Naive: last week's volume", "Ensemble P50"), ("ETS P50", "Ensemble P50"),
         ("LightGBM P50", "Ensemble P50"), ("Ensemble P50", "Ensemble P70"), ("Ensemble P70", "Ensemble P80"),
         ("Ensemble P90", "Ensemble P80"), ("Ensemble P60", "Ensemble P70")]


def pairwise(weeks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in PAIRS:
        p = paired(weeks, a).loc[b]
        rows.append({"comparison": f"{b} vs {a}", "saving / week": p["saving"], "SE": p["se"],
                     "t": p["saving"] / p["se"] if p["se"] > 0 else np.nan,
                     "weeks cheaper": f"{int(p['wins'])} of {int(p['weeks'])}"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cost of forecast error
def error_cost_curve(daily, sigmas=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5), seeds=(0, 1, 2),
                     params: LaborParams = DEFAULT_PARAMS) -> pd.DataFrame:
    """Staff to an unbiased noisy forecast (actual x lognormal noise) and measure weekly cost.

    Each week is evaluated independently (no backlog carry, terminal penalty on) so the only thing
    that varies is forecast accuracy. The shift split is the true one, to isolate volume error.
    """
    rows = []
    for o in origins():
        dates = pd.date_range(o, periods=7)
        actual = daily.loc[dates, ["units", "open", "day_share"]].copy()
        actual["day_share"] = actual["day_share"].fillna(0.5)
        for sigma in sigmas:
            for seed in (seeds if sigma > 0 else (0,)):
                rng = np.random.default_rng(hash((o.value, seed)) % 2**32)
                noise = np.exp(sigma * rng.standard_normal(7) - sigma**2 / 2)
                demand = actual.assign(units=actual["units"] * noise)
                plan = solve_plan(demand, 0.5, params, with_shadow=False)
                ex = execute_plan(plan.plan, actual, params, terminal=True)
                m = actual["open"].to_numpy()
                rows.append({"origin": o, "sigma": sigma, "seed": seed, "total": ex["total"],
                             "wape": wape(actual["units"][m], demand["units"][m])})
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    daily = load_daily()
    bt = pd.read_parquet(BACKTEST_FILE)
    t0 = time.time()

    weeks = pd.concat([run_policy(daily, bt, m, q, name=n) for n, (m, q) in POLICIES.items()], ignore_index=True)
    weeks.to_parquet(RESULTS / "policy_weeks.parquet")
    summ = summarize(weeks)
    summ.to_csv(RESULTS / "policy_summary.csv")
    pw = pairwise(weeks)
    pw.to_csv(RESULTS / "paired_comparisons.csv", index=False)
    print(f"[{time.time()-t0:.0f}s] policies\n", summ.round(2).to_string(), "\n", pw.round(2).to_string(), flush=True)

    sens = []
    for ot in (0.0, 1.0, 2.0, 3.0, 4.0):
        p = DEFAULT_PARAMS.with_changes(max_ot_hours_per_worker=ot)
        for q in ("q50", "q90"):
            w = run_policy(daily, bt, "ensemble", q, p, name=f"Ensemble P{q[1:]}")
            sens.append(w.assign(max_ot=ot))
    sens = pd.concat(sens)
    s_ot = sens.groupby(["policy", "max_ot"])[["total", "labor", "backlog_penalty", "idle_hours", "late_units"]].mean()
    s_ot.to_csv(RESULTS / "sensitivity_ot.csv")
    print(f"[{time.time()-t0:.0f}s] OT sensitivity\n", s_ot.round(0).to_string())

    sens = []
    for cap in (0, 5, 15, 30):
        p = DEFAULT_PARAMS.with_changes(max_temps=cap)
        for q in ("q50", "q90"):
            w = run_policy(daily, bt, "ensemble", q, p, name=f"Ensemble P{q[1:]}")
            sens.append(w.assign(max_temps=cap))
    sens = pd.concat(sens)
    s_t = sens.groupby(["policy", "max_temps"])[["total", "labor", "backlog_penalty", "idle_hours", "late_units"]].mean()
    s_t.to_csv(RESULTS / "sensitivity_temps.csv")
    print(f"[{time.time()-t0:.0f}s] temp-cap sensitivity\n", s_t.round(0).to_string())

    curve = error_cost_curve(daily)
    curve.to_csv(RESULTS / "error_cost_curve.csv", index=False)
    c = curve.groupby("sigma")[["wape", "total"]].mean()
    print(f"[{time.time()-t0:.0f}s] cost of forecast error\n", c.round(3).to_string())


if __name__ == "__main__":
    main()
