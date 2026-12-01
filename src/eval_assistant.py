"""Score the scenario parser on a labeled prompt set (tests/assistant_cases.json).

    python -m src.eval_assistant            # LLM if credentials are set, else the rule-based parser
    python -m src.eval_assistant --rules    # force the offline parser

A case passes when every expected field matches; fields not listed must be empty, so the
parser also loses points for inventing changes nobody asked for.
"""
from __future__ import annotations

import json
import sys

from .assistant import Scenario, _client, parse_rule_based, parse_with_llm
from .config import ROOT

CASES = ROOT / "tests" / "assistant_cases.json"


def score(s: Scenario, exp: dict) -> list[str]:
    errs = []
    vol = exp.get("volume")
    if vol:
        days, shift, pct = vol
        hit = [c for c in s.volume_changes if sorted(c.days) == sorted(days) and c.shift == shift
               and abs(c.pct_change - pct) < 1e-6]
        if not hit:
            errs.append(f"volume {vol} not found in {[c.model_dump() for c in s.volume_changes]}")
    elif s.volume_changes:
        errs.append("unexpected volume change")
    temps = [c.max_temps for c in s.cap_changes if c.max_temps is not None]
    if "temps_cap" in exp:
        if exp["temps_cap"] not in temps:
            errs.append(f"temp cap {exp['temps_cap']} not in {temps}")
    elif temps:
        errs.append("unexpected temp cap")
    perm = [c.max_perm for c in s.cap_changes if c.max_perm is not None]
    if "perm_cap" in exp:
        if exp["perm_cap"] not in perm:
            errs.append(f"perm cap {exp['perm_cap']} not in {perm}")
    elif perm:
        errs.append("unexpected perm cap")
    if exp.get("ot") != s.max_ot_hours_per_worker and not (exp.get("ot") is None and s.max_ot_hours_per_worker is None):
        errs.append(f"ot {s.max_ot_hours_per_worker} != {exp.get('ot')}")
    if exp.get("quantile") != s.staffing_quantile:
        errs.append(f"quantile {s.staffing_quantile} != {exp.get('quantile')}")
    prod = exp.get("productivity")
    got = [(c.process, c.pct_change) for c in s.productivity_changes]
    if prod and tuple(prod) not in got or (not prod and got):
        errs.append(f"productivity {got} != {prod}")
    if exp.get("temp_wage") != s.temp_wage:
        errs.append(f"temp wage {s.temp_wage} != {exp.get('temp_wage')}")
    if sorted(exp.get("closed", [])) != sorted(s.closed_days):
        errs.append(f"closed {s.closed_days} != {exp.get('closed', [])}")
    if exp.get("unsupported") and not s.unsupported:
        errs.append("should have flagged the request as unsupported")
    return errs


def run(use_llm: bool | None = None) -> float:
    cases = json.loads(CASES.read_text())
    client = _client() if use_llm is not False else None
    mode = "llm" if client else "rules"
    passed = 0
    for c in cases:
        s = parse_with_llm(c["q"], client) if client else parse_rule_based(c["q"])
        errs = score(s, c["expect"])
        passed += not errs
        print(("PASS " if not errs else "FAIL ") + c["q"] + ("" if not errs else f"\n     {errs}"))
    acc = passed / len(cases)
    print(f"\n{mode} parser: {passed}/{len(cases)} cases exact ({acc:.0%})")
    return acc


if __name__ == "__main__":
    run(use_llm=False if "--rules" in sys.argv else None)
