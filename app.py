"""Streamlit app: forecast, staffing plan, what-if assistant, evaluation.

    streamlit run app.py
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.assistant import what_if, _client
from src.config import DEFAULT_PARAMS, FIGURES, PROCESSES, RESULTS
from src.data import day_shift_share, load_daily
from src.forecast import BACKTEST_FILE, QCOLS, metrics
from src.optimize import solve_plan
from src.plotstyle import SERIES

st.set_page_config(page_title="Warehouse Labor Planner", layout="wide")

INK, MUTED, GRID, BAND = "#0b0b0b", "#898781", "#e1e0d9", "rgba(42,120,214,0.18)"
MODEL_LABELS = {"ensemble": "Ensemble (ETS + LightGBM)", "lgbm": "LightGBM", "ets": "ETS",
                "seasonal_naive": "Seasonal naive"}


@st.cache_data
def data():
    daily = load_daily()
    bt = pd.read_parquet(BACKTEST_FILE)
    return daily, bt


@st.cache_data(show_spinner="Solving the staffing plan...")
def base_plan(origin: str, model: str, quantile: str, ot: float, temps: int):
    daily, bt = data()
    fc = week_forecast(origin, model)
    params = DEFAULT_PARAMS.with_changes(max_ot_hours_per_worker=ot, max_temps=temps)
    dem = pd.DataFrame({"units": fc["q" + quantile[1:]], "open": fc["open"]})
    share = day_shift_share(daily, pd.Timestamp(origin))
    return solve_plan(dem, share, params)


def week_forecast(origin: str, model: str) -> pd.DataFrame:
    daily, bt = data()
    f = bt[(bt["origin"] == pd.Timestamp(origin)) & (bt["model"] == model)].set_index("date")
    # plan on the site calendar (known in advance), not on realized volume
    return f[QCOLS + ["actual"]].assign(open=f["planned_open"].astype(bool))


daily, bt = data()
origins = sorted(bt["origin"].unique())

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Planning week")
    labels = {pd.Timestamp(o).strftime("%Y-%m-%d"): f"Week of {pd.Timestamp(o):%a %d %b %Y}" for o in origins}
    keys = list(labels)
    default = keys.index("2011-11-14") if "2011-11-14" in keys else len(keys) - 1
    origin = st.selectbox("Week starting", keys, index=default, format_func=labels.get)
    model = st.selectbox("Forecast model", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
    quantile = st.select_slider("Staff to forecast quantile", ["P50", "P60", "P70", "P80", "P90"], value="P50")
    st.header("Policy limits")
    ot = st.slider("Max overtime hours per worker per shift", 0.0, 4.0, DEFAULT_PARAMS.max_ot_hours_per_worker, 0.5)
    temps = st.slider("Max agency temps per shift", 0, 40, DEFAULT_PARAMS.max_temps)
    st.caption("Weeks come from the rolling backtest: every forecast uses only data before the week starts.")
    show_actual = st.toggle("Reveal actual volume for this week", value=False)

fc = week_forecast(origin, model)
plan = base_plan(origin, model, quantile, ot, temps)
params = DEFAULT_PARAMS.with_changes(max_ot_hours_per_worker=ot, max_temps=temps)

st.title("Warehouse labor planner")
st.caption("Forecast daily volume, staff four processes across two shifts at minimum cost, and ask what-if "
           "questions. The assistant translates and explains; every number comes from the forecast and the solver.")

tab_f, tab_p, tab_a, tab_e = st.tabs(["Forecast", "Staffing plan", "What-if assistant", "Evaluation"])

# ------------------------------------------------------------------ forecast
with tab_f:
    o = pd.Timestamp(origin)
    hist = daily.loc[o - pd.Timedelta(weeks=8):o - pd.Timedelta(days=1)]
    hist = hist[hist["open"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist["units"], name="Actual (history)", mode="lines+markers",
                             line=dict(color=INK, width=2), marker=dict(size=6)))
    fo = fc[fc["open"]]
    fig.add_trace(go.Scatter(x=list(fo.index) + list(fo.index[::-1]), y=list(fo["q90"]) + list(fo["q50"][::-1]),
                             fill="toself", fillcolor=BAND, line=dict(width=0), name="P50 to P90 band",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fo.index, y=fo["q50"], name="P50 forecast", mode="lines+markers",
                             line=dict(color=SERIES[0], width=2), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=fo.index, y=fo["q90"], name="P90 forecast", mode="lines",
                             line=dict(color=SERIES[0], width=2, dash="dot")))
    if show_actual:
        fig.add_trace(go.Scatter(x=fo.index, y=fo["actual"], name="Actual (held out)", mode="markers",
                                 marker=dict(color=SERIES[1], size=10, symbol="diamond")))
    fig.update_layout(height=420, hovermode="x unified", plot_bgcolor="#fcfcfb", paper_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(title="Units per day", gridcolor=GRID, tickformat=",.0f"),
                      xaxis=dict(gridcolor="rgba(0,0,0,0)"), legend=dict(orientation="h", y=1.08),
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    t = fc.copy()
    t.index = t.index.strftime("%a %d %b")
    cols = ["q50", "q90"] + (["actual"] if show_actual else [])
    st.dataframe(t.loc[:, cols].rename(columns={"q50": "P50", "q90": "P90", "actual": "Actual"}).style.format("{:,.0f}"),
                 width="stretch")
    st.subheader("Backtest accuracy, all weeks May to Dec 2011")
    m = metrics(bt).rename(index=MODEL_LABELS)
    st.dataframe(m.style.format({"WAPE": "{:.1%}", "MAPE": "{:.1%}", "bias": "{:+.1%}", "P90 coverage": "{:.0%}",
                                 "pinball P90": "{:,.0f}", "days": "{:.0f}"}), width="stretch")

# ------------------------------------------------------------------ plan
def plan_table(p) -> pd.DataFrame:
    df = p.plan.copy()
    df["day"] = df["date"].dt.strftime("%a %d %b")
    df["staff"] = df.apply(lambda r: f"{r.workers}" + (f" + {r.temps}T" if r.temps else "") +
                           (f" ({r.ot_hours:.0f}h OT)" if r.ot_hours >= 0.5 else ""), axis=1)
    df = df[df.groupby(["date", "shift"])["workers"].transform("sum") > 0]
    t = df.pivot_table(index=["day", "shift"], columns="process", values="staff", aggfunc="first", sort=False)
    return t[list(PROCESSES)]


with tab_p:
    c = plan.cost
    k1, k2, k3, k4, k5 = st.columns(5)
    def k(v):
        return f"${v/1000:,.1f}k"
    k1.metric("Weekly cost", k(c["total"]), help=f"${c['total']:,.0f} planned for the week")
    k2.metric("Regular", k(c["regular"]))
    k3.metric("Temps", k(c["temp"]))
    k4.metric("Overtime", k(c["overtime"]))
    k5.metric("Backlog", k(c["backlog_penalty"] + c["terminal_penalty"]), help="Penalty for late units")
    st.markdown("**Headcount by shift and process.** `N + kT (h OT)` = N permanent associates, k agency temps, "
                "h planned overtime hours.")
    st.dataframe(plan_table(plan), width="stretch", height=440)
    left, right = st.columns(2)
    with left:
        st.markdown("**Binding limits** in the integer plan")
        st.dataframe(pd.DataFrame(plan.binding) if plan.binding else pd.DataFrame({"": ["No caps binding"]}),
                     width="stretch", hide_index=True)
    with right:
        st.markdown("**Shadow prices** (LP relaxation): dollars saved by relaxing a limit by one unit")
        sp = plan.shadow
        if not sp.empty:
            sp = sp[~sp["constraint"].str.startswith("capacity") & (sp["value"] > 0.5)].head(10).copy()
            sp["date"] = sp["date"].dt.strftime("%a %d %b")
        st.dataframe(sp if not sp.empty else pd.DataFrame({"": ["No limit has a positive shadow price"]}),
                     width="stretch", hide_index=True)
    with st.expander("Utilization by process"):
        u = plan.plan[plan.plan["capacity"] > 0].groupby("process")[["units", "capacity"]].sum()
        u["utilization"] = u["units"] / u["capacity"]
        st.dataframe(u.loc[list(PROCESSES)].style.format({"units": "{:,.0f}", "capacity": "{:,.0f}",
                                                          "utilization": "{:.0%}"}), width="stretch")

# ------------------------------------------------------------------ assistant
with tab_a:
    live = _client() is not None
    st.info(("Claude (claude-opus-5-5) parses your question and explains the result. " if live else
             "No Anthropic credentials found: using the offline rule-based parser and templated explanation. "
             "Set ANTHROPIC_API_KEY to use Claude. ") +
            "Either way, numbers come only from the forecast and solver; a grounding check flags any that don't.")
    st.caption("Try: *What if volume is 40% higher on Friday and we can't hire temps?* · *No overtime this week* · "
               "*Pick productivity drops 15%* · *Staff to P90*")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "details" in msg:
                with st.expander("Scenario JSON, validation and plan changes"):
                    st.json(msg["details"]["scenario"])
                    st.write(msg["details"]["meta"])
                    if msg["details"]["days"] is not None:
                        st.dataframe(msg["details"]["days"], width="stretch", hide_index=True)
    if q := st.chat_input("Ask a what-if question about this week"):
        st.session_state.chat.append({"role": "user", "content": q})
        with st.spinner("Parsing, validating, re-solving..."):
            share = day_shift_share(daily, pd.Timestamp(origin))
            r = what_if(q, fc, quantile, share, params, base=plan)
        days = pd.DataFrame(r.facts["days_that_changed"]) if r.facts else None
        meta = {"parsed_by": r.parse_source, "explained_by": r.explain_source,
                "validation_errors": r.validation.errors, "warnings": r.validation.warnings,
                "ungrounded_numbers": r.ungrounded}
        body = r.explanation
        if r.facts:
            wc = r.facts["weekly_cost"]["total"]
            sign = "+" if wc["change"] >= 0 else "-"
            body = (f"**${wc['base']:,} → ${wc['scenario']:,} per week ({sign}${abs(wc['change']):,})**\n\n" + body)
        if r.validation.warnings:
            body += "\n\n_" + " ".join(r.validation.warnings) + "_"
        st.session_state.chat.append({"role": "assistant", "content": body,
                                      "details": {"scenario": json.loads(r.scenario.model_dump_json()),
                                                  "meta": meta, "days": days}})
        st.rerun()

# ------------------------------------------------------------------ evaluation
with tab_e:
    st.markdown("Each policy plans every week from its own forecast, then the plan is replayed shift by shift "
                "against actual held-out demand (fixed headcount, overtime called on the day, backlog carried over).")
    f = RESULTS / "policy_summary.csv"
    if f.exists():
        s = pd.read_csv(f, index_col=0)
        st.dataframe(s.style.format({"WAPE": "{:.1%}", "cost / week": "${:,.0f}", "labor / week": "${:,.0f}",
                                     "backlog penalty / week": "${:,.0f}", "idle hours / week": "{:,.0f}",
                                     "OT hours / week": "{:,.0f}", "late unit-days / week": "{:,.0f}",
                                     "cost per unit": "${:.3f}", "savings vs naive / week": "${:,.0f}"}),
                     width="stretch")
    for name in ["policy_costs.png", "quantile_tradeoff.png", "cost_of_error.png", "ot_sensitivity.png",
                 "forecast_backtest.png"]:
        p = FIGURES / name
        if p.exists():
            st.image(str(p))
