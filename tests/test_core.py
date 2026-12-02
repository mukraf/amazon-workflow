"""Fast tests on synthetic data: no dataset or API key needed.   pytest -q"""
from __future__ import annotations

import types

import pandas as pd
import pytest

from src.assistant import (Scenario, apply_scenario, empty_scenario, explain_template, grounding_check,
                           parse_rule_based, validate, what_if)
from src.config import DEFAULT_PARAMS
from src.optimize import Overrides, execute_plan, solve_plan

DATES = pd.date_range("2011-06-06", periods=7)
SHARE = pd.Series([0.5] * 7)


def week(units=15000.0, sat_closed=True):
    d = pd.DataFrame({"units": units, "open": True}, index=DATES)
    if sat_closed:
        d.loc[d.index.day_of_week == 5, ["units", "open"]] = [0.0, False]
    return d


def forecast_frame(units=15000.0):
    w = week(units)
    f = pd.DataFrame({c: w["units"] * m for c, m in zip(["q50", "q60", "q70", "q80", "q90"], [1, 1.05, 1.1, 1.2, 1.3])})
    f["open"] = w["open"]
    return f


# ------------------------------------------------------------------ optimizer
def test_plan_meets_demand_and_flow_balance():
    r = solve_plan(week(), SHARE, with_shadow=False)
    p = r.plan
    # pack can never process more than pick has produced (cumulatively)
    cum = p.pivot_table(index=["date", "shift"], columns="process", values="units", aggfunc="sum", sort=False).cumsum()
    assert (cum["pack"] <= cum["pick"] + 1e-6).all()
    assert (cum["ship"] <= cum["pack"] + 1e-6).all()
    # capacity respected
    assert (p["units"] <= p["capacity"] * (1 + 1e-6) + 1e-3).all()   # solver tolerance
    # integral headcount, at least one lead per process on open shifts, none on closed days
    assert (p["workers"] == p["workers"].round()).all()
    open_rows = p[p["date"].dt.day_of_week != 5]
    assert (open_rows["workers"] >= 1).all()
    assert (p.loc[p["date"].dt.day_of_week == 5, ["workers", "temps"]].to_numpy() == 0).all()
    # nearly all outbound volume shipped by the end of the week
    assert p.loc[(p["process"] == "ship")]["units"].sum() >= 0.98 * week()["units"].sum()


def test_caps_respected_and_cost_increases_when_tighter():
    base = solve_plan(week(30000), SHARE, with_shadow=False)
    tight = solve_plan(week(30000), SHARE, DEFAULT_PARAMS.with_changes(max_temps=0, max_ot_hours_per_worker=0),
                       with_shadow=False)
    assert tight.plan["temps"].sum() == 0 and tight.plan["ot_hours"].sum() == pytest.approx(0, abs=1e-6)
    per = base.plan.groupby(["date", "shift"])
    assert (per["temps"].sum() <= DEFAULT_PARAMS.max_temps).all()
    assert tight.total >= base.total - 1e-6


def test_override_caps_one_day():
    ov = Overrides(max_temps={(DATES[4].strftime("%Y-%m-%d"), None): 0})
    r = solve_plan(week(32000), SHARE, overrides=ov, with_shadow=False)
    assert r.plan.loc[r.plan["date"] == DATES[4], "temps"].sum() == 0


def test_shadow_prices_positive_when_headcount_binds():
    r = solve_plan(week(45000), SHARE, DEFAULT_PARAMS.with_changes(max_temps=0, max_ot_hours_per_worker=0))
    hc = r.shadow[r.shadow["constraint"] == "permanent headcount cap"]
    assert (hc["value"] > 0).any()


# ------------------------------------------------------------------ replay
def test_execute_plan_perfect_forecast_has_no_late_work_left():
    actual = week().assign(day_share=0.5)
    r = solve_plan(actual, SHARE, with_shadow=False)
    ex = execute_plan(r.plan, actual, terminal=True)
    assert sum(ex["end_backlog"].values()) < 1.0
    assert ex["labor"] == pytest.approx(ex["regular"] + ex["overtime"] + ex["temp"])


def test_execute_plan_understaffed_creates_backlog_and_overtime():
    plan = solve_plan(week(10000), SHARE, with_shadow=False).plan
    ex = execute_plan(plan, week(20000).assign(day_share=0.5))
    assert ex["late_units"] > 0 and ex["ot_hours"] > 0


# ------------------------------------------------------------------ assistant
def test_rule_parser_headline_question():
    s = parse_rule_based("What if volume is 40% higher next Friday and we can't hire temps?")
    assert s.volume_changes[0].days == ["Fri"] and s.volume_changes[0].pct_change == 40
    assert any(c.max_temps == 0 for c in s.cap_changes)


def test_validation_rejects_out_of_range():
    s = empty_scenario()
    s.max_ot_hours_per_worker = 12
    s.wage = 2
    v = validate(s)
    assert not v.ok and len(v.errors) == 2


def test_apply_scenario_shift_specific_volume():
    s = parse_rule_based("Evening shift on Wednesday gets 30% more volume")
    dem, p, ov = apply_scenario(s, forecast_frame(), "P50", SHARE)
    wed = DATES[2]
    assert dem.at[wed, "units"] == pytest.approx(15000 * 0.5 + 15000 * 0.5 * 1.3)
    assert dem.at[wed, "day_share"] == pytest.approx(7500 / 17250)


def test_grounding_check_flags_invented_numbers():
    facts = {"weekly_cost": {"total": {"base": 61289, "scenario": 70000, "change": 8711}}, "pct": 14.2,
             "days": [{"day": "Fri 18 Nov", "perm": 90}]}
    assert grounding_check("Cost rises by +$8,711 to $70,000 (14.2%) on Fri 18 Nov.", facts) == []
    assert grounding_check("Cost rises to $70.0k, about $61.3k before.", facts) == []      # display rounding is fine
    assert grounding_check("Cost rises by $9,999.", facts) == ["$9,999"]
    assert grounding_check("Cost falls: -$8,711.", facts) == ["-$8,711"]                   # wrong explicit sign
    assert grounding_check("It costs $17.6k more.", facts) == ["$17.6k"]                   # rescaled invention
    assert grounding_check("We need 18 more temps.", facts) == ["18"]                       # 18 only appears in a date
    assert grounding_check("About twenty thousand dollars.", facts) == ["twenty", "thousand"]


def test_rule_parser_does_not_misread_hours_or_signs():
    assert parse_rule_based("Both shifts lose 2 hours to a fire drill").max_ot_hours_per_worker is None
    s = parse_rule_based("Volume up 20% with less overtime")
    assert s.volume_changes[0].pct_change == 20
    s = parse_rule_based("No overtime on Thursday")
    assert s.max_ot_hours_per_worker is None and s.unsupported


def test_solver_rejects_infeasible_caps():
    ov = Overrides(max_perm={(DATES[0].strftime("%Y-%m-%d"), None): 2})   # fewer than the 4 required leads
    with pytest.raises(RuntimeError):
        solve_plan(week(), SHARE, overrides=ov, with_shadow=False)


def _fake_client(scenario: Scenario, explanation: str):
    """Mimics the two SDK calls the assistant makes."""
    def parse(**kw):
        assert kw["model"] == "claude-opus-5-5" and kw["output_format"] is Scenario
        return types.SimpleNamespace(stop_reason="end_turn", parsed_output=scenario)

    def create(**kw):
        return types.SimpleNamespace(stop_reason="end_turn",
                                     content=[types.SimpleNamespace(type="text", text=explanation)])
    return types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(parse=parse, create=create)))


def test_what_if_llm_path_withholds_ungrounded_explanation():
    s = parse_rule_based("No overtime this week")
    client = _fake_client(s, "This will cost exactly $123,456 more.")   # invented number
    r = what_if("No overtime this week", forecast_frame(), "P50", SHARE, client=client)
    assert r.parse_source == "llm"
    assert r.explain_source == "template" and "withheld" in r.explanation


def test_what_if_template_is_grounded():
    s = parse_rule_based("Volume is 40% higher on Friday and we can't hire temps")
    client = _fake_client(s, "Plan changes on Friday.")
    r = what_if("Volume is 40% higher on Friday and we can't hire temps", forecast_frame(25000), "P50", SHARE,
                client=client)
    assert r.result.total > r.base.total
    assert grounding_check(explain_template(r.facts), r.facts, r.question) == []
