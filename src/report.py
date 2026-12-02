"""Figures and headline numbers for the README from results/ (run after src.forecast and src.evaluate)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import plotstyle as ps
from .config import FIGURES, RESULTS
from .forecast import BACKTEST_FILE, metrics

plt = ps.plt
LABELS = {"seasonal_naive": "Seasonal naive", "ets": "ETS", "lgbm": "LightGBM", "ensemble": "Ensemble"}


def fig_forecast(bt: pd.DataFrame) -> None:
    e = bt[(bt["model"] == "ensemble") & bt["open"]].sort_values("date")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(e["date"], e["q50"], e["q90"], color=ps.BLUE_LIGHT, lw=0, label="P50 to P90", step=None)
    ax.plot(e["date"], e["q50"], color=ps.SERIES[0], lw=1.5, label="Ensemble P50")
    ax.plot(e["date"], e["actual"], color=ps.INK, lw=0, marker="o", ms=3, label="Actual")
    ps.thousands(ax)
    ax.set_ylabel("Units per day")
    ax.set_title("Rolling 7-day-ahead forecasts, May to Dec 2011 (each week uses only prior data)")
    ax.legend(loc="upper left", ncol=3)
    fig.savefig(FIGURES / "forecast_backtest.png")
    plt.close(fig)


def fig_wape(m: pd.DataFrame) -> None:
    m = m.sort_values("WAPE", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    colors = [ps.MODEL_COLORS[k] for k in m.index]
    ax.barh([LABELS[k] for k in m.index], m["WAPE"] * 100, color=colors, height=0.6)
    for i, (w, c) in enumerate(zip(m["WAPE"], m["P90 coverage"])):
        ax.text(w * 100 + 0.4, i, f"{w:.1%}  ·  P90 covers {c:.0%}", va="center", color=ps.INK2, fontsize=9)
    ax.set_xlim(0, m["WAPE"].max() * 100 * 1.6)
    ax.set_xlabel("WAPE (%), lower is better")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title("Forecast accuracy over 183 held-out open days")
    fig.savefig(FIGURES / "forecast_wape.png")
    plt.close(fig)


def fig_policy(summary: pd.DataFrame) -> None:
    s = summary.drop(index=[i for i in summary.index
                            if i.startswith("Ensemble P") and i not in ("Ensemble P50", "Ensemble P70", "Ensemble P80", "Ensemble P90")])
    s = s.sort_values("cost / week", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(s))
    ax.barh(y, s["labor / week"], color=ps.SERIES[0], height=0.62, label="Labor (regular + OT + temps)")
    ax.barh(y, s["backlog penalty / week"], left=s["labor / week"], color=ps.SERIES[1], height=0.62,
            label="Backlog penalty", edgecolor=ps.SURFACE, linewidth=2)
    for i, v in enumerate(s["cost / week"]):
        ax.text(v + 400, i, f"${v:,.0f}", va="center", color=ps.INK2, fontsize=9)
    ax.set_yticks(y, s.index)
    ax.set_xlim(0, s["cost / week"].max() * 1.15)
    ps.dollars(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("Average realized cost per week (31 held-out weeks)")
    ax.set_title("Plans replayed against actual demand", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    fig.savefig(FIGURES / "policy_costs.png")
    plt.close(fig)


def fig_quantile(summary: pd.DataFrame) -> None:
    rows = [f"Ensemble P{q}" for q in (50, 60, 70, 80, 90)]
    s = summary.loc[rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    a1.plot(range(5), s["cost / week"], color=ps.SERIES[0], marker="o", ms=8)
    a1.set_xticks(range(5), [r.split()[-1] for r in rows])
    ps.dollars(a1)
    a1.set_title("Total cost per week by staffing quantile")
    a1.set_xlabel("Forecast quantile staffed to")
    a2.plot(s["idle hours / week"], s["late unit-days / week"], color=ps.MUTED, lw=1, zorder=1)
    a2.scatter(s["idle hours / week"], s["late unit-days / week"], color=ps.SERIES[0], s=64, zorder=2,
               edgecolor=ps.SURFACE, linewidth=2)
    for r, x, yv in zip(rows, s["idle hours / week"], s["late unit-days / week"]):
        a2.annotate(r.split()[-1], (x, yv), textcoords="offset points", xytext=(6, 6), color=ps.INK2, fontsize=9)
    ps.thousands(a2)
    a2.set_xlabel("Idle paid hours per week")
    a2.set_ylabel("Late unit-days per week")
    a2.set_title("Idle labor vs late work")
    fig.tight_layout()
    fig.savefig(FIGURES / "quantile_tradeoff.png")
    plt.close(fig)


def cost_of_error(curve: pd.DataFrame, summary: pd.DataFrame) -> dict:
    c = curve.groupby("sigma")[["wape", "total"]].mean()
    base = c.loc[0.0, "total"]
    c["excess"] = c["total"] - base
    # The curve is convex, so report interpolated values rather than one linear slope.
    xw, ye = (c["wape"] * 100).to_numpy(), c["excess"].to_numpy()
    oracle = summary.loc["Oracle (perfect forecast)", "cost / week"]
    pol = summary.loc[["Naive: last week's volume", "ETS P50", "LightGBM P50", "Ensemble P50"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(c["wape"] * 100, c["excess"], color=ps.SERIES[0], marker="o", ms=7, label="Synthetic unbiased error (curve)")
    keys = {"Naive: last week's volume": "seasonal_naive", "ETS P50": "ets", "LightGBM P50": "lgbm", "Ensemble P50": "ensemble"}
    offsets = {"Naive: last week's volume": (-8, 6, "right"), "ETS P50": (8, 4, "left"),
               "LightGBM P50": (9, -3, "left"), "Ensemble P50": (-8, -3, "right")}
    for name, r in pol.iterrows():
        ax.scatter(r["WAPE"] * 100, r["cost / week"] - oracle, s=80, color=ps.MODEL_COLORS[keys[name]],
                   edgecolor=ps.SURFACE, linewidth=2, zorder=3)
        dx, dy, ha = offsets[name]
        ax.annotate(name.replace(": last week's volume", " (last week)"), (r["WAPE"] * 100, r["cost / week"] - oracle),
                    textcoords="offset points", xytext=(dx, dy), fontsize=9, color=ps.INK2, ha=ha)
    ax.text(0.99, 0.04, "Dots: real forecasts, realized cost above the oracle policy", transform=ax.transAxes,
            ha="right", fontsize=8.5, color=ps.MUTED)
    ax.set_xlim(-1, max(34, xw.max() + 2))
    assert xw.max() >= summary.loc["Naive: last week's volume", "WAPE"] * 100, \
        "error curve must extend past the naive WAPE so nothing is extrapolated"
    ps.dollars(ax)
    ax.set_xlabel("WAPE of the staffing forecast (%)")
    ax.set_ylabel("Cost above perfect forecast / week")
    ax.set_title("What forecast error costs")
    ax.legend(loc="upper left")
    fig.savefig(FIGURES / "cost_of_error.png")
    plt.close(fig)
    nv, en = summary.loc["Naive: last week's volume"], summary.loc["Ensemble P50"]
    w_nv, w_en = nv["WAPE"] * 100, en["WAPE"] * 100
    cost_at = lambda w: float(np.interp(w, xw, ye))
    return {"curve": c.reset_index().to_dict("records"),
            "naive_wape": nv["WAPE"], "ensemble_wape": en["WAPE"],
            "realized_saving_per_week": nv["cost / week"] - en["cost / week"],
            "curve_saving_per_week": cost_at(w_nv) - cost_at(w_en),
            "curve_excess_at_ensemble": cost_at(w_en), "curve_excess_at_naive": cost_at(w_nv),
            # slope of the curve over the 5 WAPE points centered on the ensemble's accuracy
            "marginal_per_point_near_ensemble": (cost_at(w_en + 2.5) - cost_at(w_en - 2.5)) / 5,
            "marginal_interval_wape": [w_en - 2.5, w_en + 2.5],
            "curve_max_wape": float(xw.max()),
            "naive_excess_realized": nv["cost / week"] - oracle, "ensemble_excess_realized": en["cost / week"] - oracle,
            "oracle_cost": oracle}


def fig_ot(s_ot: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for (pol, g), col in zip(s_ot.groupby("policy"), (ps.SERIES[0], ps.SERIES[1])):
        ax.plot(g["max_ot"], g["total"], marker="o", ms=7, color=col, label=pol)
    ps.dollars(ax)
    ax.set_xlabel("Overtime cap (hours per worker per shift)")
    ax.set_ylabel("Realized cost / week")
    ax.set_title("Overtime flexibility is worth more when staffing to P50")
    ax.legend()
    fig.savefig(FIGURES / "ot_sensitivity.png")
    plt.close(fig)


def main() -> None:
    ps.apply()
    FIGURES.mkdir(exist_ok=True)
    bt = pd.read_parquet(BACKTEST_FILE)
    m = metrics(bt)
    m.to_csv(RESULTS / "forecast_metrics.csv")
    fig_forecast(bt)
    fig_wape(m)
    summary = pd.read_csv(RESULTS / "policy_summary.csv", index_col=0)
    fig_policy(summary)
    fig_quantile(summary)
    ce = cost_of_error(pd.read_csv(RESULTS / "error_cost_curve.csv"), summary)
    s_ot = pd.read_csv(RESULTS / "sensitivity_ot.csv")
    fig_ot(s_ot)
    (RESULTS / "headline.json").write_text(json.dumps(ce, indent=2, default=float))
    print(json.dumps({k: v for k, v in ce.items() if k != "curve"}, indent=2, default=float))


if __name__ == "__main__":
    main()
