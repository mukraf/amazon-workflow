"""What-if assistant: plain English -> validated scenario JSON -> solver -> grounded explanation.

Design rule: the LLM never produces numbers. It only
  1. translates the manager's question into a `Scenario` (structured output, schema-enforced), and
  2. explains a facts table that our code computed from the forecast and the solver.
Code validates the scenario before anything is solved, and a grounding check flags any number
in the explanation that does not appear in the facts.

Without ANTHROPIC_API_KEY (or another Anthropic credential) both LLM steps fall back to
deterministic code: a rule-based parser and a templated explanation.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from .config import DEFAULT_PARAMS, PROCESSES, LaborParams
from .optimize import Overrides, PlanResult, solve_plan

MODEL = "claude-opus-5-5"
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
Weekday = Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
Shift = Literal["both", "day", "evening"]
Process = Literal["receive", "pick", "pack", "ship"]
Quantile = Literal["P50", "P60", "P70", "P80", "P90"]


# --------------------------------------------------------------------------- schema
class VolumeChange(BaseModel):
    days: list[Weekday] = Field(description="Weekdays affected; all seven for the whole week")
    shift: Shift = Field(description="'both' unless the user names a shift")
    pct_change: float = Field(description="Percent change in volume, e.g. 40 for +40%, -20 for -20%")


class CapChange(BaseModel):
    days: list[Weekday] = Field(description="Weekdays affected; all seven for the whole week")
    shift: Shift
    max_temps: Optional[int] = Field(description="New cap on agency temps per shift (0 = no temps), or null")
    max_perm: Optional[int] = Field(description="New cap on permanent associates per shift, or null")


class ProductivityChange(BaseModel):
    process: Process
    pct_change: float = Field(description="Percent change in units per labor hour, e.g. -10")


class Scenario(BaseModel):
    interpretation: str = Field(description="One sentence restating the request as understood")
    volume_changes: list[VolumeChange]
    cap_changes: list[CapChange]
    productivity_changes: list[ProductivityChange]
    max_ot_hours_per_worker: Optional[float] = Field(description="New overtime cap in hours per worker per shift, or null")
    wage: Optional[float] = Field(description="New permanent hourly wage in dollars, or null")
    temp_wage: Optional[float] = Field(description="New agency temp hourly rate in dollars, or null")
    staffing_quantile: Optional[Quantile] = Field(description="Forecast quantile to staff to, or null to keep the current one")
    closed_days: list[Weekday] = Field(description="Days the site is closed in this scenario")
    unsupported: list[str] = Field(description="Parts of the request this schema cannot express")


def empty_scenario(text: str = "Baseline plan") -> Scenario:
    return Scenario(interpretation=text, volume_changes=[], cap_changes=[], productivity_changes=[],
                    max_ot_hours_per_worker=None, wage=None, temp_wage=None, staffing_quantile=None,
                    closed_days=[], unsupported=[])


# --------------------------------------------------------------------------- LLM client
def _client():
    """Anthropic client if any credential is configured, else None (offline mode)."""
    try:
        import anthropic
    except ImportError:
        return None
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("ANTHROPIC_PROFILE")):
        return None
    try:
        return anthropic.Anthropic()
    except Exception:
        return None


PARSE_SYSTEM = """You translate a warehouse manager's what-if question into a staffing scenario.
The site plans one week (Mon to Sun) with two shifts (day, evening) and four processes
(receive, pick, pack, ship). Relative dates such as "next Friday" or "tomorrow is Friday" refer to
that weekday in the planning week. "The weekend" means Sat and Sun.

Rules:
- Only fill a field when the question asks for that change; leave everything else empty or null.
- Express volume and productivity changes as percents (+40 for "40% higher", -15 for "15% lower").
  "Double" is +100, "half" is -50.
- "Can't hire temps" or "no temps" means a cap change with max_temps = 0 on the affected days
  (all seven days if no day is named).
- "No overtime" means max_ot_hours_per_worker = 0. The overtime cap applies to the whole week; if the
  user limits overtime on specific days only, put that in `unsupported` instead.
- "Staff to P90" / "be conservative" / "plan for a bad day" means staffing_quantile = "P90";
  "staff to the median" means "P50".
- Never invent numbers the question does not state. Anything you cannot express goes in `unsupported`."""


def parse_with_llm(question: str, client=None) -> Scenario:
    client = client or _client()
    resp = client.beta.messages.parse(
        model=MODEL,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low"},
        system=PARSE_SYSTEM,
        messages=[{"role": "user", "content": question}],
        output_format=Scenario,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"model did not return a scenario (stop_reason={resp.stop_reason})")
    return resp.parsed_output


# --------------------------------------------------------------------------- offline parser
_DAY_WORDS = {
    "mon": "Mon", "monday": "Mon", "tue": "Tue", "tues": "Tue", "tuesday": "Tue", "wed": "Wed",
    "wednesday": "Wed", "thu": "Thu", "thur": "Thu", "thurs": "Thu", "thursday": "Thu", "fri": "Fri",
    "friday": "Fri", "sat": "Sat", "saturday": "Sat", "sun": "Sun", "sunday": "Sun",
}


def _days_in(text: str) -> list[str]:
    t = text.lower()
    if re.search(r"\bweekend\b", t):
        return ["Sat", "Sun"]
    found = [d for w, d in _DAY_WORDS.items() if re.search(rf"\b{w}\b", t)]
    return sorted(set(found), key=WEEKDAYS.index)


def _shift_in(text: str) -> str:
    t = text.lower()
    if re.search(r"\b(evening|night|second|pm)\s+shift\b|\bevenings?\b", t):
        return "evening"
    if re.search(r"\b(day|morning|first|am)\s+shift\b|\bmornings?\b", t):
        return "day"
    return "both"


_UP = r"higher|more|up|increase[sd]?|above|rise[sn]?|jump[sd]?|grow[sn]?|faster|spike[sd]?"
_DOWN = r"lower|less|down|drop[sp]?(?:ed)?|decrease[sd]?|below|slower|fall[sn]?|fell"
_OT = r"(?:\bover\s?time\b|\bot\b)"


def parse_rule_based(question: str) -> Scenario:
    """Deterministic fallback parser for the common phrasings. Conservative: unknown -> unsupported."""
    q = question.strip()
    t = q.lower()
    s = empty_scenario(f"(offline parser) {q}")
    # keep day lists ("Tuesday and Wednesday") inside one clause before splitting on "and"
    t_split = re.sub(r"\b(\w+day|mon|tue|wed|thu|fri|sat|sun)\s*(?:,|and)\s+(?=\w+day\b)", r"\1 & ", t)
    t_split = re.sub(r"\b(\w+day|mon|tue|wed|thu|fri|sat|sun)\s*(?:,|and)\s+(?=\w+day\b)", r"\1 & ", t_split)
    clauses = re.split(r"\band\b|,|;|\bbut\b|\bwhile\b", t_split)
    all_days = list(WEEKDAYS)
    q_days = _days_in(t) or all_days
    for c in clauses:
        days = _days_in(c) or q_days
        shift = _shift_in(c)
        proc = next((p for p in PROCESSES if re.search(rf"\b{p}(ing|er|ers)?\b", c)), None)
        # "40% higher" / "up 20%": the sign comes from the direction word attached to the number,
        # never from elsewhere in the clause ("up 20% with less overtime" is +20%).
        m1 = re.search(rf"(\d+(?:\.\d+)?)\s*%\s*({_UP}|{_DOWN})\b", c)
        m2 = re.search(rf"\b({_UP}|{_DOWN})\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%", c)
        pct = None
        if m1:
            pct = float(m1.group(1)) * (-1 if re.fullmatch(_DOWN, m1.group(2)) else 1)
        elif m2:
            pct = float(m2.group(2)) * (-1 if re.fullmatch(_DOWN, m2.group(1)) else 1)
        elif re.search(r"\bdoubl", c):
            pct = 100.0
        elif re.search(r"\b(halve[sd]?|half)\b", c):
            pct = -50.0
        if pct is not None:
            if proc and re.search(r"productiv|uph|rate|slower|faster", c):
                s.productivity_changes.append(ProductivityChange(process=proc, pct_change=pct))
            else:
                s.volume_changes.append(VolumeChange(days=days, shift=shift, pct_change=pct))
        if re.search(r"(no|can't|cannot|can not|without|zero|unable to (hire|use|get))\s+(hire\s+|use\s+|get\s+|any\s+)?(agency\s+)?temps?", c):
            # "40% more on Friday and we can't hire temps" -> the cap applies to the day the question is about
            s.cap_changes.append(CapChange(days=days, shift=shift, max_temps=0, max_perm=None))
        else:
            mt = re.search(r"(?:only|max(?:imum)?|at most|up to|cap(?:ped)? (?:at|to)?)\s*(?:(?:get|have|hire|use|book)\s+)?(\d+)\s+(?:agency\s+)?temps?", c)
            if mt:
                s.cap_changes.append(CapChange(days=days if _days_in(c) else all_days, shift=shift,
                                               max_temps=int(mt.group(1)), max_perm=None))
        mp = re.search(r"(?:only|max(?:imum)?|at most|up to)\s*(\d+)\s+(?:permanent\s+)?(?:associates|workers|people|staff)", c)
        if mp:
            s.cap_changes.append(CapChange(days=days if _days_in(c) else all_days, shift=shift, max_temps=None,
                                           max_perm=int(mp.group(1))))
        ot_cap = None
        if re.search(rf"\bno\s+{_OT}|without\s+{_OT}|can't\s+(use|approve)\s+{_OT}", c):
            ot_cap = 0.0
        else:
            mo = re.search(rf"{_OT}[^0-9]{{0,25}}(\d+(?:\.\d+)?)\s*h", c) or \
                re.search(rf"(\d+(?:\.\d+)?)\s*h(?:ours?|rs?)?\s+(?:of\s+)?{_OT}", c)
            if mo:
                ot_cap = float(mo.group(1))
        if ot_cap is not None:
            if _days_in(c) and len(_days_in(c)) < 7:
                # the model has one overtime cap for the whole week; don't silently widen a day-specific one
                s.unsupported.append(f"overtime cap on {'/'.join(_days_in(c))} only (only a whole-week "
                                     f"overtime cap can be modeled)")
            else:
                s.max_ot_hours_per_worker = ot_cap
        mw = re.search(r"temp[^$]{0,30}\$\s*(\d+(?:\.\d+)?)", c)
        if mw:
            s.temp_wage = float(mw.group(1))
        elif (mw := re.search(r"(?:wage|pay)[^$]{0,30}\$\s*(\d+(?:\.\d+)?)", c)):
            s.wage = float(mw.group(1))
        if re.search(r"\bclosed?\b|\bshut", c) and _days_in(c):
            s.closed_days = sorted(set(s.closed_days) | set(_days_in(c)), key=WEEKDAYS.index)
    mq = re.search(r"\bp(50|60|70|80|90)\b", t)
    if mq:
        s.staffing_quantile = f"P{mq.group(1)}"
    elif re.search(r"conservative|bad day|worst case|safe side", t):
        s.staffing_quantile = "P90"
    if not any([s.volume_changes, s.cap_changes, s.productivity_changes, s.max_ot_hours_per_worker is not None,
                s.wage, s.temp_wage, s.staffing_quantile, s.closed_days]):
        s.unsupported.append(q)
    s.interpretation = describe(s)
    return s


def _dayset(days) -> str:
    return "every day" if len(days) == 7 else "/".join(days)


def describe(s: Scenario) -> str:
    """Human-readable summary of a scenario, built from its fields."""
    bits = []
    for c in s.volume_changes:
        bits.append(f"volume {c.pct_change:+g}% on {_dayset(c.days)}" + ("" if c.shift == "both" else f" ({c.shift} shift)"))
    for c in s.cap_changes:
        if c.max_temps is not None:
            bits.append(f"temps capped at {c.max_temps} per shift on {_dayset(c.days)}"
                        + ("" if c.shift == "both" else f" ({c.shift} shift)"))
        if c.max_perm is not None:
            bits.append(f"permanent headcount capped at {c.max_perm} on {_dayset(c.days)}"
                        + ("" if c.shift == "both" else f" ({c.shift} shift)"))
    for c in s.productivity_changes:
        bits.append(f"{c.process} productivity {c.pct_change:+g}%")
    if s.max_ot_hours_per_worker is not None:
        bits.append(f"overtime capped at {s.max_ot_hours_per_worker:g} h per worker per shift")
    if s.wage is not None:
        bits.append(f"permanent wage ${s.wage:g}/h")
    if s.temp_wage is not None:
        bits.append(f"temp rate ${s.temp_wage:g}/h")
    if s.staffing_quantile:
        bits.append(f"staff to {s.staffing_quantile}")
    if s.closed_days:
        bits.append(f"closed on {_dayset(s.closed_days)}")
    return ("Scenario: " + "; ".join(bits)) if bits else "No supported change found"


def parse(question: str, client=None) -> tuple[Scenario, str]:
    """Returns (scenario, source) where source is 'llm' or 'rules'."""
    client = client or _client()
    if client is not None:
        try:
            return parse_with_llm(question, client), "llm"
        except Exception as e:                       # network, auth, refusal -> deterministic fallback
            s = parse_rule_based(question)
            s.interpretation += f" [LLM unavailable: {type(e).__name__}]"
            return s, "rules"
    return parse_rule_based(question), "rules"


# --------------------------------------------------------------------------- validation
@dataclass
class Validation:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def validate(s: Scenario, params: LaborParams = DEFAULT_PARAMS) -> Validation:
    v = Validation(ok=True)
    for c in s.volume_changes:
        if not -90 <= c.pct_change <= 300:
            v.errors.append(f"volume change {c.pct_change:+.0f}% is outside the supported range (-90% to +300%)")
        if not c.days:
            v.errors.append("a volume change names no days")
    for c in s.productivity_changes:
        if not -60 <= c.pct_change <= 100:
            v.errors.append(f"{c.process} productivity change {c.pct_change:+.0f}% is outside -60% to +100%")
    for c in s.cap_changes:
        if c.max_temps is not None and not 0 <= c.max_temps <= 200:
            v.errors.append(f"temp cap {c.max_temps} must be between 0 and 200")
        if c.max_perm is not None and not len(PROCESSES) * params.min_per_process <= c.max_perm <= 500:
            v.errors.append(f"permanent headcount cap {c.max_perm} must be between "
                            f"{len(PROCESSES) * params.min_per_process} and 500")
    if s.max_ot_hours_per_worker is not None and not 0 <= s.max_ot_hours_per_worker <= 6:
        v.errors.append("overtime cap must be between 0 and 6 hours per worker per shift")
    for name, val in (("wage", s.wage), ("temp wage", s.temp_wage)):
        if val is not None and not 8 <= val <= 100:
            v.errors.append(f"{name} ${val} is outside $8 to $100 per hour")
    if "Sat" in [d for c in s.volume_changes for d in c.days if len(c.days) < 7]:
        v.warnings.append("Saturday is normally closed, so a Saturday volume change has no effect unless the site opens")
    if s.unsupported:
        v.warnings.append("not modeled: " + "; ".join(s.unsupported))
    v.ok = not v.errors
    return v


# --------------------------------------------------------------------------- apply + solve
def apply_scenario(s: Scenario, forecast: pd.DataFrame, base_quantile: str, day_share: pd.Series,
                   params: LaborParams = DEFAULT_PARAMS):
    """Return (demand, params, overrides) for the solver. forecast: index=date, cols q50..q90, open."""
    qcol = "q" + (s.staffing_quantile or base_quantile)[1:]
    dem = pd.DataFrame({"units": forecast[qcol].astype(float), "open": forecast["open"].astype(bool)})
    dem["day_share"] = [float(day_share[d.day_of_week]) for d in dem.index]
    wd = {d: WEEKDAYS[d.day_of_week] for d in dem.index}
    for c in s.volume_changes:
        f = 1 + c.pct_change / 100
        for d in dem.index:
            if wd[d] not in c.days:
                continue
            u, sh = dem.at[d, "units"], dem.at[d, "day_share"]
            day_u = u * sh * (f if c.shift in ("both", "day") else 1)
            eve_u = u * (1 - sh) * (f if c.shift in ("both", "evening") else 1)
            dem.at[d, "units"] = day_u + eve_u
            dem.at[d, "day_share"] = day_u / (day_u + eve_u) if day_u + eve_u > 0 else sh
    for d in dem.index:
        if wd[d] in s.closed_days:
            dem.at[d, "open"] = False
    p = params
    if s.productivity_changes:
        uph = dict(p.uph)
        for c in s.productivity_changes:
            uph[c.process] = uph[c.process] * (1 + c.pct_change / 100)
        p = p.with_changes(uph=uph)
    if s.max_ot_hours_per_worker is not None:
        p = p.with_changes(max_ot_hours_per_worker=float(s.max_ot_hours_per_worker))
    if s.wage is not None:
        p = p.with_changes(wage=float(s.wage))
    if s.temp_wage is not None:
        p = p.with_changes(temp_wage=float(s.temp_wage))
    ov = Overrides()
    for c in s.cap_changes:
        for d in dem.index:
            if wd[d] not in c.days:
                continue
            shifts = [None] if c.shift == "both" else [c.shift]
            for sh in shifts:
                key = (d.strftime("%Y-%m-%d"), sh)
                if c.max_temps is not None:
                    ov.max_temps[key] = int(c.max_temps)
                if c.max_perm is not None:
                    ov.max_perm[key] = int(c.max_perm)
    return dem, p, ov


def _r(x, nd=0):
    return round(float(x), nd) if nd else int(round(float(x)))


def build_facts(base: PlanResult, scen: PlanResult, base_dem: pd.DataFrame, scen_dem: pd.DataFrame,
                s: Scenario) -> dict:
    """Every number the explanation is allowed to use. Computed by code, never by the LLM."""
    def per_day(r: PlanResult):
        g = r.plan.groupby("date")
        return pd.DataFrame({"perm": g["workers"].sum(), "temps": g["temps"].sum(), "ot_hours": g["ot_hours"].sum()})

    bd, sd = per_day(base), per_day(scen)
    days = []
    for d in bd.index:
        b_units, s_units = base_dem.at[d, "units"] * base_dem.at[d, "open"], scen_dem.at[d, "units"] * scen_dem.at[d, "open"]
        row = {"day": f"{d:%a %d %b}", "volume_base": _r(b_units), "volume_scenario": _r(s_units),
               "perm_base": _r(bd.at[d, "perm"]), "perm_scenario": _r(sd.at[d, "perm"]),
               "temps_base": _r(bd.at[d, "temps"]), "temps_scenario": _r(sd.at[d, "temps"]),
               "ot_hours_base": _r(bd.at[d, "ot_hours"]), "ot_hours_scenario": _r(sd.at[d, "ot_hours"])}
        if any(row[f"{k}_base"] != row[f"{k}_scenario"] for k in ("volume", "perm", "temps", "ot_hours")):
            days.append(row)

    def late(r: PlanResult):
        e = r.plan[(r.plan["shift"] == "evening") & r.plan["process"].isin(["pick", "pack", "ship"])]
        return e["backlog_end"].sum()

    cost = {k: {"base": _r(base.cost[k]), "scenario": _r(scen.cost[k]), "change": _r(scen.cost[k] - base.cost[k])}
            for k in ("regular", "overtime", "temp", "backlog_penalty", "terminal_penalty", "total")}
    pct = (scen.total - base.total) / base.total * 100 if base.total else 0.0
    shadow = []
    if not scen.shadow.empty:
        sp = scen.shadow[~scen.shadow["constraint"].str.startswith("capacity") & (scen.shadow["value"] > 0.5)]
        for r in sp.head(5).itertuples():
            shadow.append({"constraint": r.constraint, "when": f"{r.date:%a %d %b} {r.shift}",
                           "relax_by": r.unit, "saves_dollars": _r(r.value)})
    binding = scen.binding[:8]
    return {
        "scenario": s.interpretation,
        "weekly_volume": {"base": _r((base_dem["units"] * base_dem["open"]).sum()),
                          "scenario": _r((scen_dem["units"] * scen_dem["open"]).sum())},
        "weekly_cost": cost,
        "cost_change_pct": round(pct, 1),
        "late_units_end_of_day_total": {"base": _r(late(base)), "scenario": _r(late(scen))},
        "days_that_changed": days,
        "binding_constraints": binding,
        "shadow_prices": shadow,
        "shadow_price_note": "from the LP relaxation: dollars saved per unit of relaxation",
    }


@dataclass
class WhatIfResult:
    question: str
    scenario: Scenario
    parse_source: str
    validation: Validation
    base: PlanResult | None = None
    result: PlanResult | None = None
    facts: dict | None = None
    explanation: str = ""
    explain_source: str = ""
    ungrounded: list = field(default_factory=list)


# --------------------------------------------------------------------------- explanation
EXPLAIN_SYSTEM = """You explain a warehouse staffing what-if result to a site manager in plain English.
You receive a JSON facts table computed by a forecast model and an optimization solver.

Hard rules:
- Use only numbers that appear in the facts, copied exactly as written (you may add $ and % signs
  and thousands separators). Do not calculate, round, add, subtract or estimate any new number.
- If a number you want is not in the facts, describe the direction in words instead.

Cover, in under 150 words: what changed in the plan (headcount, temps, overtime, on which days),
what it costs versus the baseline, and which constraint is the bottleneck (binding constraints and
shadow prices: a shadow price is how many dollars one more unit of that limit would save).
Plain sentences, no headings."""


def explain_with_llm(facts: dict, client=None) -> str:
    client = client or _client()
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium"},
        system=EXPLAIN_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(facts, default=str)}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("explanation refused")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def explain_template(facts: dict) -> str:
    c = facts["weekly_cost"]
    tot = c["total"]
    direction = "raises" if tot["change"] > 0 else "lowers" if tot["change"] < 0 else "does not change"
    sign = "+" if tot["change"] >= 0 else "-"
    parts = [f"{facts['scenario']}. This {direction} the planned weekly cost from ${tot['base']:,} to "
             f"${tot['scenario']:,} ({sign}${abs(tot['change']):,}, {facts['cost_change_pct']:+}%)."]
    names = {"regular": "regular pay", "overtime": "overtime", "temp": "temps", "backlog_penalty": "backlog penalty",
             "terminal_penalty": "end-of-week backlog penalty"}
    moves = [f"{names[k]} {'+' if v['change'] > 0 else '-'}${abs(v['change']):,}" for k, v in c.items()
             if k != "total" and v["change"] != 0]
    if moves:
        parts.append("What moved: " + ", ".join(moves) + ".")
    # days whose volume changed first, then the biggest staffing moves; overtime shifts of a couple of hours
    # on their own are within the solver's 0.5% optimality gap, so they are not worth narrating
    material = [d for d in facts["days_that_changed"]
                if d["volume_base"] != d["volume_scenario"] or d["perm_base"] != d["perm_scenario"]
                or d["temps_base"] != d["temps_scenario"] or abs(d["ot_hours_scenario"] - d["ot_hours_base"]) >= 3]
    days = sorted(material, key=lambda d: (d["volume_base"] == d["volume_scenario"],
                  -abs(d["ot_hours_scenario"] - d["ot_hours_base"]) - abs(d["temps_scenario"] - d["temps_base"])))
    for d in days[:3]:
        parts.append(f"{d['day']}: volume {d['volume_base']:,} to {d['volume_scenario']:,} units, permanent "
                     f"{d['perm_base']} to {d['perm_scenario']}, temps {d['temps_base']} to {d['temps_scenario']}, "
                     f"overtime {d['ot_hours_base']} to {d['ot_hours_scenario']} hours.")
    lu = facts["late_units_end_of_day_total"]
    if lu["scenario"] != lu["base"]:
        parts.append(f"Units still waiting at the end of each day add up to {lu['scenario']:,} (baseline {lu['base']:,}).")
    if facts["shadow_prices"]:
        sp = facts["shadow_prices"][0]
        parts.append(f"Bottleneck: the {sp['constraint']} on {sp['when']}; {sp['relax_by']} would save "
                     f"about ${sp['saves_dollars']:,}.")
    elif facts["binding_constraints"]:
        b = facts["binding_constraints"][0]
        parts.append(f"Binding limit: {b['constraint']} on {b['period']} ({b['limit']}).")
    else:
        parts.append("No headcount, temp or overtime cap is binding: the plan has slack.")
    return " ".join(parts)


# A number token: optional sign, optional $, digits, optional k/m scale or % suffix.
_NUM = re.compile(r"(?<![\w.])([-+−]?)\$?(\d[\d,]*(?:\.\d+)?)(?:\s?(k|m|bn)\b|(%))?", re.IGNORECASE)
# Day-of-month inside a date such as "Fri 18 Nov" or "18 November": a label, not a quantity.
_MONTHS = r"jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
_DATE_NUM = re.compile(rf"\b(?:mon|tue|wed|thu|fri|sat|sun)\w*\s+\d{{1,2}}\b|\b\d{{1,2}}\s+(?:{_MONTHS})\w*\b|\b(?:{_MONTHS})\w*\s+\d{{1,2}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b", re.IGNORECASE)
# Spelled-out quantities can't be checked against the facts, so they are flagged outright.
_NUM_WORDS = re.compile(r"\b(?:eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
                        r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion)s?\b",
                        re.IGNORECASE)
_SCALE = {"k": 1e3, "m": 1e6, "bn": 1e9}


def _numbers(text: str) -> list[tuple[str, float, bool]]:
    """(token, signed value, has_explicit_sign) for every number in `text` that isn't part of a date."""
    masked = _DATE_NUM.sub(lambda m: " " * len(m.group(0)), text)
    out = []
    for m in _NUM.finditer(masked):
        sign, digits, scale, _pct = m.groups()
        try:
            v = float(digits.replace(",", "")) * _SCALE.get((scale or "").lower(), 1.0)
        except ValueError:
            continue
        neg = sign in ("-", "−")
        out.append((text[m.start():m.end()].strip(), -v if neg else v, bool(sign)))
    return out


def _fact_numbers(obj, out: set) -> set:
    """Every signed number in the facts (dates excluded)."""
    if isinstance(obj, dict):
        for v in obj.values():
            _fact_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _fact_numbers(v, out)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        out.update(v for _, v, _ in _numbers(obj))
    return out


def _matches(x: float, a: float) -> bool:
    """Equal up to display rounding: one decimal for small numbers, 0.5% for large ones ($87.3k vs 87,271)."""
    if abs(a) < 100:
        return abs(x - a) < 0.051
    return abs(x - a) <= 0.005 * abs(a)


def grounding_check(text: str, facts: dict, question: str = "") -> list[str]:
    """Numbers in `text` that are not in the facts or the user's question.

    Catches: invented or altered values, values rescaled with k/m, a wrong explicit sign ("-$8,711"
    when the fact is +8,711), and spelled-out quantities. Does not catch: a correct number attached to
    the wrong label or direction word ("cost falls by $8,711"); that needs the structured template.
    """
    allowed = _fact_numbers(facts, set()) | {v for _, v, _ in _numbers(question)}
    bad = []
    for tok, x, signed in _numbers(text):
        ok = any(_matches(x, a) for a in allowed) if signed else any(_matches(abs(x), abs(a)) for a in allowed)
        if not ok:
            bad.append(tok)
    bad += [m.group(0) for m in _NUM_WORDS.finditer(text)]
    return bad


# --------------------------------------------------------------------------- orchestration
def what_if(question: str, forecast: pd.DataFrame, base_quantile: str, day_share: pd.Series,
            params: LaborParams = DEFAULT_PARAMS, init_backlog: dict | None = None,
            base: PlanResult | None = None, client=None) -> WhatIfResult:
    client = client if client is not None else _client()
    scen, src = parse(question, client)
    val = validate(scen, params)
    out = WhatIfResult(question, scen, src, val)
    if not val.ok:
        out.explanation = "I could not run this scenario: " + "; ".join(val.errors)
        out.explain_source = "validation"
        return out
    base_dem, base_p, base_ov = apply_scenario(empty_scenario(), forecast, base_quantile, day_share, params)
    if base is None:
        base = solve_plan(base_dem, day_share, base_p, init_backlog, base_ov)
    dem, p, ov = apply_scenario(scen, forecast, base_quantile, day_share, params)
    res = solve_plan(dem, day_share, p, init_backlog, ov)
    facts = build_facts(base, res, base_dem, dem, scen)
    out.base, out.result, out.facts = base, res, facts
    text, esrc = None, "template"
    if client is not None:
        try:
            text, esrc = explain_with_llm(facts, client), "llm"
        except Exception:
            text = None
    if text is None:
        text = explain_template(facts)
    out.ungrounded = grounding_check(text, facts, question)
    if out.ungrounded and esrc == "llm":
        # Never show an LLM explanation with invented numbers: fall back to the template.
        text, esrc = explain_template(facts) + f" (LLM explanation withheld: ungrounded numbers {out.ungrounded})", "template"
        out.ungrounded = grounding_check(explain_template(facts), facts, question)
    out.explanation, out.explain_source = text, esrc
    return out
