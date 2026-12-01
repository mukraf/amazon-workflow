"""Shared matplotlib style: reference palette, thin marks, recessive axes."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE_LIGHT = "#b7d3f6"   # sequential step 150, for bands

# Fixed color per entity, never by rank
MODEL_COLORS = {
    "actual": INK,
    "seasonal_naive": SERIES[1],
    "ets": SERIES[2],
    "lgbm": SERIES[3],
    "ensemble": SERIES[0],
    "oracle": SERIES[6],
}
PROCESS_COLORS = {"receive": SERIES[0], "pick": SERIES[1], "pack": SERIES[2], "ship": SERIES[3]}


def apply() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False,
        "legend.fontsize": 9, "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "axes.prop_cycle": mpl.cycler(color=SERIES), "figure.dpi": 110, "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def thousands(ax, axis: str = "y") -> None:
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k" if abs(v) >= 1000 else f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def dollars(ax, axis: str = "y") -> None:
    fmt = mpl.ticker.FuncFormatter(lambda v, _: f"${v/1000:,.0f}k" if abs(v) >= 1000 else f"${v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


__all__ = ["apply", "thousands", "dollars", "plt", "SERIES", "MODEL_COLORS", "PROCESS_COLORS",
           "INK", "INK2", "MUTED", "GRID", "BLUE_LIGHT", "SURFACE"]
