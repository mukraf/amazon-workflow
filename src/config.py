"""Central assumptions for the labor-planning model.

Everything in LaborParams is an ASSUMPTION, not observed data. The UCI dataset gives
us demand only; productivity rates, wages, caps and penalties are set to plausible
values for a mid-size each-pick fulfillment center and documented in the README.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

PROCESSES = ("receive", "pick", "pack", "ship")
SHIFTS = ("day", "evening")
OUTBOUND = ("pick", "pack", "ship")

# Data cleaning
LINE_QTY_CAP = 500           # ~P99.9 of line quantity; bigger lines are pallet/case moves
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "C2", "ADJUST", "ADJUST2", "BANK CHARGES", "PADS", "D", "S",
    "AMAZONFEE", "CRUK", "B", "TEST001", "TEST002",
}
NON_PRODUCT_PREFIXES = ("GIFT_", "DCGS")
DAY_SHIFT_LAST_HOUR = 12     # orders stamped 06:00-12:59 are released to the day shift

# Backtest window
TEST_START = "2011-05-02"    # first rolling origin (a Monday)
TEST_END = "2011-12-04"      # last full Mon-Sun week in the data


@dataclass(frozen=True)
class LaborParams:
    # units per labor hour (UPH) for a permanent, trained associate
    uph: dict = field(default_factory=lambda: {"receive": 220.0, "pick": 95.0, "pack": 140.0, "ship": 380.0})
    shift_hours: float = 8.0
    wage: float = 19.00                 # $/h, permanent associate
    ot_multiplier: float = 1.5          # overtime premium
    temp_wage: float = 24.00            # $/h billed by the staffing agency
    temp_efficiency: float = 0.85       # temps produce 85% of a trained associate's UPH
    max_perm: dict = field(default_factory=lambda: {"day": 50, "evening": 40})  # per shift
    max_temps: int = 15                 # per shift
    max_ot_hours_per_worker: float = 2.0  # per shift
    min_per_process: int = 1            # a lead per process on every open shift
    backlog_penalty_outbound: float = 0.40  # $ per unit per shift a customer order waits
    backlog_penalty_inbound: float = 0.10   # $ per unit per shift a receipt waits
    terminal_penalty: float = 1.00      # $ per unit still in backlog at the end of the horizon

    @property
    def ot_wage(self) -> float:
        return self.wage * self.ot_multiplier

    def with_changes(self, **kw) -> "LaborParams":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ot_wage"] = self.ot_wage
        return d


DEFAULT_PARAMS = LaborParams()
