"""Minimum-cost weekly staffing plan (PuLP + CBC) and a replay of a fixed plan against actual demand.

Index sets
    p in P = {receive, pick, pack, ship}
    t in T = ordered (date, shift) periods, shift in {day, evening}

Decision variables (open periods only)
    x[p,t] in Z+   permanent associates          y[p,t] in Z+   agency temps
    o[p,t] >= 0    overtime hours                q[p,t] >= 0    units processed
    b[p,t] >= 0    backlog at the end of t

See README "Model formulation" for the full math. Shadow prices come from the LP relaxation
(integrality dropped), the standard way to get marginal values out of a MILP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pulp

from .config import DEFAULT_PARAMS, OUTBOUND, PROCESSES, SHIFTS, LaborParams

SOLVER_OPTS = dict(msg=False, gapRel=0.005, timeLimit=20)   # 0.5% gap: peak weeks solve in ~1 s


# --------------------------------------------------------------------------- inputs
def build_periods(demand: pd.DataFrame, day_share: pd.Series | dict | float) -> pd.DataFrame:
    """Expand daily demand to (date, shift) periods with outbound and inbound arrivals.

    demand: index = date, columns `units` (planning volume) and optional `open` (bool),
            optional `day_share` (per-date override of the shift split).
    day_share: share of a weekday's outbound units released to the day shift (Series by dow 0-6).
    Inbound receipts are assumed equal to the day's outbound units and arrive on the day shift.
    """
    rows = []
    for d, r in demand.iterrows():
        d = pd.Timestamp(d)
        is_open = bool(r.get("open", r["units"] > 0))
        if "day_share" in demand.columns and pd.notna(r.get("day_share")):
            s = float(r["day_share"])
        elif isinstance(day_share, (int, float)):
            s = float(day_share)
        else:
            s = float(day_share[d.day_of_week])
        u = float(r["units"]) if is_open else 0.0
        rows.append({"date": d, "shift": "day", "open": is_open, "outbound": u * s, "inbound": u})
        rows.append({"date": d, "shift": "evening", "open": is_open, "outbound": u * (1 - s), "inbound": 0.0})
    per = pd.DataFrame(rows)
    per["t"] = range(len(per))
    return per


@dataclass
class Overrides:
    """Per-period cap overrides, keyed by (date 'YYYY-MM-DD', shift) or (date, None) for both shifts."""
    max_temps: dict = field(default_factory=dict)
    max_perm: dict = field(default_factory=dict)

    def get(self, which: str, date: pd.Timestamp, shift: str, default):
        table = getattr(self, which)
        key = date.strftime("%Y-%m-%d")
        if (key, shift) in table:
            return table[(key, shift)]
        if (key, None) in table:
            return table[(key, None)]
        return default


# --------------------------------------------------------------------------- model
def _build_model(per: pd.DataFrame, params: LaborParams, init_backlog: dict, relax: bool,
                 ov: Overrides) -> tuple[pulp.LpProblem, dict]:
    cat = pulp.LpContinuous if relax else pulp.LpInteger
    H, P = params.shift_hours, PROCESSES
    T = list(per["t"])
    open_t = [t for t in T if per.at[t, "open"]]
    m = pulp.LpProblem("weekly_staffing", pulp.LpMinimize)

    x = {(p, t): pulp.LpVariable(f"x_{p}_{t}", lowBound=params.min_per_process, cat=cat) for p in P for t in open_t}
    y = {(p, t): pulp.LpVariable(f"y_{p}_{t}", lowBound=0, cat=cat) for p in P for t in open_t}
    o = {(p, t): pulp.LpVariable(f"o_{p}_{t}", lowBound=0) for p in P for t in open_t}
    q = {(p, t): pulp.LpVariable(f"q_{p}_{t}", lowBound=0) for p in P for t in open_t}
    b = {(p, t): pulp.LpVariable(f"b_{p}_{t}", lowBound=0) for p in P for t in T}

    def qv(p, t):
        return q[(p, t)] if (p, t) in q else 0

    pen = {p: (params.backlog_penalty_inbound if p == "receive" else params.backlog_penalty_outbound) for p in P}
    labor = pulp.lpSum(params.wage * H * x[k] + params.ot_wage * o[k] + params.temp_wage * H * y[k] for k in x)
    backlog_cost = pulp.lpSum(pen[p] * b[(p, t)] for p in P for t in T)
    terminal = pulp.lpSum(params.terminal_penalty * b[(p, T[-1])] for p in P)
    m += labor + backlog_cost + terminal

    cons = {"flow": {}, "cap": {}, "ot": {}, "headcount": {}, "temps": {}}
    for t in T:
        date, shift = per.at[t, "date"], per.at[t, "shift"]
        inflow = {"receive": per.at[t, "inbound"], "pick": per.at[t, "outbound"],
                  "pack": qv("pick", t), "ship": qv("pack", t)}
        for p in P:
            prev = b[(p, t - 1)] if t > 0 else init_backlog.get(p, 0.0)
            c = b[(p, t)] == prev + inflow[p] - qv(p, t)
            m += c, f"flow_{p}_{t}"
            cons["flow"][(p, t)] = c
        if t not in open_t:
            continue
        for p in P:
            uph = params.uph[p]
            c = q[(p, t)] <= uph * (H * x[(p, t)] + o[(p, t)] + params.temp_efficiency * H * y[(p, t)])
            m += c, f"cap_{p}_{t}"
            cons["cap"][(p, t)] = c
            c = o[(p, t)] <= params.max_ot_hours_per_worker * x[(p, t)]
            m += c, f"ot_{p}_{t}"
            cons["ot"][(p, t)] = c
        cap_perm = ov.get("max_perm", date, shift, params.max_perm[shift])
        cap_temp = ov.get("max_temps", date, shift, params.max_temps)
        c = pulp.lpSum(x[(p, t)] for p in P) <= cap_perm
        m += c, f"headcount_{t}"
        cons["headcount"][t] = c
        c = pulp.lpSum(y[(p, t)] for p in P) <= cap_temp
        m += c, f"temps_{t}"
        cons["temps"][t] = c
    return m, {"x": x, "y": y, "o": o, "q": q, "b": b, "cons": cons, "T": T, "open_t": open_t}


@dataclass
class PlanResult:
    status: str
    cost: dict            # regular, overtime, temp, backlog_penalty, terminal_penalty, total
    plan: pd.DataFrame    # one row per (date, shift, process)
    periods: pd.DataFrame
    shadow: pd.DataFrame  # marginal values from the LP relaxation
    binding: list         # human-readable binding caps in the integer solution
    params: LaborParams

    @property
    def total(self) -> float:
        return self.cost["total"]

    def staffing(self) -> pd.DataFrame:
        """Pivot: rows date x shift, columns process -> 'perm + temp' headcount."""
        return self.plan.pivot_table(index=["date", "shift"], columns="process",
                                     values=["workers", "temps"], aggfunc="sum")


def _val(v) -> float:
    return float(v.value() or 0.0) if hasattr(v, "value") else float(v)


def solve_plan(demand: pd.DataFrame, day_share, params: LaborParams = DEFAULT_PARAMS,
               init_backlog: dict | None = None, overrides: Overrides | None = None,
               with_shadow: bool = True) -> PlanResult:
    init_backlog = init_backlog or {}
    ov = overrides or Overrides()
    per = build_periods(demand, day_share)
    m, v = _build_model(per, params, init_backlog, relax=False, ov=ov)
    m.solve(pulp.PULP_CBC_CMD(**SOLVER_OPTS))
    status = pulp.LpStatus[m.status]
    # Accept a proven optimum, or an integer-feasible incumbent found before the time limit.
    # Anything else (infeasible, unbounded, no solution) is an error, never a plan.
    if m.sol_status not in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible):
        raise RuntimeError(f"no feasible staffing plan: solver status {status}, "
                           f"solution status {pulp.LpSolution[m.sol_status]}")

    H = params.shift_hours
    rows = []
    for t in v["T"]:
        date, shift = per.at[t, "date"], per.at[t, "shift"]
        for p in PROCESSES:
            k = (p, t)
            w = round(_val(v["x"][k])) if k in v["x"] else 0
            tp = round(_val(v["y"][k])) if k in v["y"] else 0
            ot = _val(v["o"][k]) if k in v["o"] else 0.0
            qq = _val(v["q"][k]) if k in v["q"] else 0.0
            cap = params.uph[p] * (H * w + ot + params.temp_efficiency * H * tp)
            rows.append({"date": date, "shift": shift, "process": p, "workers": w, "temps": tp,
                         "ot_hours": ot, "units": qq, "capacity": cap, "backlog_end": _val(v["b"][k]),
                         "utilization": qq / cap if cap > 0 else np.nan})
    plan = pd.DataFrame(rows)
    pen = {p: (params.backlog_penalty_inbound if p == "receive" else params.backlog_penalty_outbound) for p in PROCESSES}
    cost = {
        "regular": params.wage * H * plan["workers"].sum(),
        "overtime": params.ot_wage * plan["ot_hours"].sum(),
        "temp": params.temp_wage * H * plan["temps"].sum(),
        "backlog_penalty": float(sum(pen[r.process] * r.backlog_end for r in plan.itertuples())),
        "terminal_penalty": params.terminal_penalty * plan.loc[plan["date"].eq(plan["date"].max()) & plan["shift"].eq("evening"), "backlog_end"].sum(),
    }
    cost["total"] = float(sum(cost.values()))

    binding = _binding(plan, per, params, ov)
    shadow = _shadow_prices(per, params, init_backlog, ov) if with_shadow else pd.DataFrame()
    return PlanResult(status, cost, plan, per, shadow, binding, params)


def _binding(plan: pd.DataFrame, per: pd.DataFrame, params: LaborParams, ov: Overrides) -> list:
    out = []
    g = plan.groupby(["date", "shift"])
    for (date, shift), r in g:
        if not per.loc[(per["date"] == date) & (per["shift"] == shift), "open"].iloc[0]:
            continue
        lab = f"{date:%a %d %b} {shift}"
        cp = ov.get("max_perm", date, shift, params.max_perm[shift])
        ct = ov.get("max_temps", date, shift, params.max_temps)
        perm_binds = r["workers"].sum() >= cp
        if perm_binds:
            out.append({"period": lab, "constraint": "permanent headcount cap", "limit": cp})
        if ct > 0:
            temp_binds = r["temps"].sum() >= ct
        else:
            # Temps banned: we can't see unmet demand for temps in the integer plan, so treat the
            # ban as binding when the shift is also full of permanent associates.
            temp_binds = perm_binds
        if temp_binds:
            out.append({"period": lab, "constraint": "temp cap", "limit": ct})
        for rr in r.itertuples():
            if rr.workers > 0 and rr.ot_hours >= params.max_ot_hours_per_worker * rr.workers - 1e-6 and rr.ot_hours > 0:
                out.append({"period": lab, "constraint": f"overtime cap ({rr.process})",
                            "limit": params.max_ot_hours_per_worker * rr.workers})
    return out


def _shadow_prices(per: pd.DataFrame, params: LaborParams, init_backlog: dict, ov: Overrides) -> pd.DataFrame:
    """Marginal value of relaxing each cap by one unit, from the LP relaxation (dollars saved)."""
    m, v = _build_model(per, params, init_backlog, relax=True, ov=ov)
    m.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[m.status] != "Optimal":
        return pd.DataFrame()
    rows = []
    for t, c in v["cons"]["headcount"].items():
        rows.append({"date": per.at[t, "date"], "shift": per.at[t, "shift"], "constraint": "permanent headcount cap",
                     "unit": "+1 associate", "value": -(c.pi or 0.0)})
    for t, c in v["cons"]["temps"].items():
        rows.append({"date": per.at[t, "date"], "shift": per.at[t, "shift"], "constraint": "temp cap",
                     "unit": "+1 temp", "value": -(c.pi or 0.0)})
    # +1 OT hour allowance per worker on a process relaxes `o <= otmax*x` by x units of rhs
    for (p, t), c in v["cons"]["ot"].items():
        xval = v["x"][(p, t)].value() or 0.0
        rows.append({"date": per.at[t, "date"], "shift": per.at[t, "shift"], "constraint": f"overtime cap ({p})",
                     "unit": "+1 OT hour per worker", "value": -(c.pi or 0.0) * xval})
    for (p, t), c in v["cons"]["cap"].items():
        rows.append({"date": per.at[t, "date"], "shift": per.at[t, "shift"], "constraint": f"capacity ({p})",
                     "unit": "+1 unit of capacity", "value": -(c.pi or 0.0)})
    sp = pd.DataFrame(rows)
    sp["value"] = sp["value"].clip(lower=0).round(2)
    return sp.sort_values("value", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- execution replay
def execute_plan(plan: pd.DataFrame, actual: pd.DataFrame, params: LaborParams = DEFAULT_PARAMS,
                 init_backlog: dict | None = None, terminal: bool = False) -> dict:
    """Replay a fixed headcount plan against actual demand, shift by shift.

    - Permanent and temp headcount are fixed by the plan (paid whether busy or not).
    - Overtime is decided at the end of each shift, once that shift's work is known (never with
      knowledge of later shifts): called when work would otherwise remain and an OT hour costs
      less per unit than letting that unit wait a day (2 shifts of backlog penalty).
    - Idle hours are paid hours (associates + temps) not needed for the work processed.
    - Unfinished work carries over as backlog and is penalized every shift it waits.
    `actual` must have columns units, open and day_share (the realized shift split).
    """
    H = params.shift_hours
    back = {p: float((init_backlog or {}).get(p, 0.0)) for p in PROCESSES}
    per = build_periods(actual, 0.5)
    staff = plan.set_index(["date", "shift", "process"])
    pen = {p: (params.backlog_penalty_inbound if p == "receive" else params.backlog_penalty_outbound) for p in PROCESSES}
    reg = ot_cost = temp = pen_cost = idle = ot_hours = 0.0
    late_units = 0.0
    for r in per.itertuples():
        inflow_pick = r.outbound
        produced = {}
        for p in PROCESSES:
            key = (r.date, r.shift, p)
            w = float(staff.at[key, "workers"]) if key in staff.index else 0.0
            tp = float(staff.at[key, "temps"]) if key in staff.index else 0.0
            reg += params.wage * H * w
            temp += params.temp_wage * H * tp
            inflow = {"receive": r.inbound, "pick": inflow_pick,
                      "pack": produced.get("pick", 0.0), "ship": produced.get("pack", 0.0)}[p]
            avail = back[p] + inflow
            uph = params.uph[p]
            eff_hours = H * w + params.temp_efficiency * H * tp           # productive-equivalent hours
            paid_hours = H * (w + tp)
            q_reg = min(avail, uph * eff_hours) if r.open else 0.0
            if paid_hours > 0:
                idle += paid_hours * (1 - q_reg / (uph * eff_hours))      # share of capacity unused, in paid hours
            remaining = avail - q_reg
            q_ot = 0.0
            if r.open and remaining > 1e-9 and w > 0 and params.ot_wage / uph <= 2 * pen[p]:
                h = min(remaining / uph, params.max_ot_hours_per_worker * w)
                q_ot = h * uph
                ot_hours += h
                ot_cost += params.ot_wage * h
            produced[p] = q_reg + q_ot
            back[p] = avail - produced[p]
            pen_cost += pen[p] * back[p]
        if r.shift == "evening":
            late_units += sum(back[p] for p in OUTBOUND)
    term = params.terminal_penalty * sum(back.values()) if terminal else 0.0
    total = reg + ot_cost + temp + pen_cost + term
    labor = reg + ot_cost + temp
    return {"regular": reg, "overtime": ot_cost, "temp": temp, "labor": labor, "backlog_penalty": pen_cost,
            "terminal_penalty": term, "total": total, "idle_hours": idle, "ot_hours": ot_hours,
            "late_units": late_units, "end_backlog": back,
            "outbound_units": float(per["outbound"].sum())}
