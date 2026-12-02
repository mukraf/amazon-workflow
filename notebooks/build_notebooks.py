"""Build and execute the EDA notebook.

The nbconvert CLI is broken on this machine (user-level Jupyter config), so we build the
notebook with nbformat and execute it with nbclient directly.
Run from the project root:  python notebooks/build_notebooks.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md("# 01 · Exploratory data analysis: daily fulfillment volume\n\n"
       "Demand source: **UCI Online Retail II** (UK online gift wholesaler, Dec 2009 to Dec 2011). "
       "Workload unit = one item unit to receive, pick, pack and ship. Cleaning rules are in `src/data.py`: "
       "cancellations, postage, fees and non-product codes removed; line quantity capped at 500 (bulk pallet moves).\n\n"
       "Questions that drive the forecast and plan design:\n"
       "1. Weekly seasonality and closed days?\n2. Trend and holiday peak?\n"
       "3. How is volume split across the two shifts?\n4. How noisy is a day, i.e. how much does P90 sit above P50?"),
    code("import sys, pathlib\nROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()\n"
         "sys.path.insert(0, str(ROOT))\nimport numpy as np, pandas as pd\n"
         "from src.data import load_daily, load_hourly\nfrom src import plotstyle as ps\nfrom src.config import FIGURES\n"
         "ps.apply(); plt = ps.plt\nFIGURES.mkdir(exist_ok=True)\n"
         "daily = load_daily()\nopen_days = daily[daily['open']]\n"
         "print(f\"{daily.index.min().date()} to {daily.index.max().date()}: {len(daily)} calendar days, {len(open_days)} open\")\n"
         "open_days[['units','lines','orders']].describe().round(0)"),
    md("## 1 · The series and its trend"),
    code("fig, ax = plt.subplots(figsize=(11, 3.8))\n"
         "ax.plot(open_days.index, open_days['units'], color=ps.BLUE_LIGHT, lw=1, label='Daily units (open days)')\n"
         "ax.plot(open_days.index, open_days['units'].rolling(28, min_periods=10).mean(), color=ps.SERIES[0], label='28-open-day mean')\n"
         "ps.thousands(ax); ax.set_ylabel('Units')\n"
         "ax.set_title('Daily units: flat base, strong Sep to Nov ramp both years')\n"
         "for yr in (2010, 2011):\n"
         "    ax.axvspan(pd.Timestamp(f'{yr}-09-01'), pd.Timestamp(f'{yr}-11-30'), color=ps.GRID, alpha=.5, lw=0)\n"
         "ax.legend(loc='upper left'); fig.savefig(FIGURES/'eda_daily_series.png'); plt.show()"),
    md("Two years with one clear pattern: a flat base of about 15k units/day, then a Sep to Nov ramp that roughly "
       "doubles volume ahead of Christmas. The site closes for about two weeks over Christmas/New Year. "
       "This is a UK B2B gift seller, so there is no Black Friday spike as such: the peak is the pre-Christmas wholesale build. "
       "Last-year features (`ly_ramp`: how much volume grew over the same weeks last year; `ly_rel_day`: last "
       "year's same day relative to its level) are how the forecast can anticipate it."),
    md("## 2 · Day-of-week pattern and closed days"),
    code("names = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']\n"
         "dow = daily.assign(name=daily['dow'].map(dict(enumerate(names))))\n"
         "print('Open share by weekday:'); print(dow.groupby('name', sort=False)['open'].mean().reindex(names).round(2))\n"
         "fig, ax = plt.subplots(figsize=(7.5, 3.6))\n"
         "data = [open_days.loc[open_days['dow']==d, 'units'] for d in [0,1,2,3,4,6]]\n"
         "bp = ax.boxplot(data, tick_labels=['Mon','Tue','Wed','Thu','Fri','Sun'], widths=.5, patch_artist=True, showfliers=False,\n"
         "                medianprops=dict(color=ps.INK, lw=1.5), boxprops=dict(facecolor=ps.BLUE_LIGHT, edgecolor=ps.SERIES[0]),\n"
         "                whiskerprops=dict(color=ps.MUTED), capprops=dict(color=ps.MUTED))\n"
         "ps.thousands(ax); ax.set_ylabel('Units per day')\n"
         "ax.set_title('Thursday is the heaviest day; Sunday the lightest; Saturday closed')\n"
         "fig.savefig(FIGURES/'eda_day_of_week.png'); plt.show()\n"
         "open_days.groupby('dow')['units'].agg(['mean','median','std']).rename(index=dict(enumerate(names))).round(0)"),
    md("Saturday is closed (one exception in two years) and Sunday runs at roughly 55% of a Mon to Thu day. "
       "The weekly cycle is strong enough that 'same day last week' is a credible baseline. "
       "Every other closure is a UK bank holiday, Easter Sunday or the 24 Dec to 3 Jan shutdown. That calendar "
       "(`src/data.py: planned_open`) reproduces every closed day in the data, so forecasts and plans use it "
       "instead of learning closures from realized volume."),
    md("## 3 · Hour of day and the shift split"),
    code("hourly = load_hourly()\n"
         "prof = hourly.groupby('hour')['units'].sum() / hourly['units'].sum()\n"
         "fig, ax = plt.subplots(figsize=(7.5, 3.4))\n"
         "cols = [ps.SERIES[0] if h <= 12 else ps.SERIES[1] for h in prof.index]\n"
         "ax.bar(prof.index, prof.values*100, color=cols, width=.8)\n"
         "ax.set_xlabel('Order hour'); ax.set_ylabel('% of units')\n"
         "ax.text(9.5, prof.max()*100*.95, 'released to day shift', color=ps.INK2, ha='center', fontsize=9)\n"
         "ax.text(16, prof.max()*100*.95, 'released to evening shift', color=ps.INK2, ha='center', fontsize=9)\n"
         "ax.set_title('Orders land between 08:00 and 18:00, peaking at noon')\n"
         "fig.savefig(FIGURES/'eda_hour_of_day.png'); plt.show()\n"
         "share = open_days.groupby('dow')['day_share'].mean().rename(index=dict(enumerate(names)))\n"
         "print('Mean share of units released to the day shift, by weekday:'); print(share.round(2))"),
    md("Orders stamped before 13:00 are released to the day shift (06:00 to 14:30); the rest go to the evening shift. "
       "About half the volume lands on each shift; Friday skews to the day shift (~59%), Thursday and Sunday to the evening. The optimizer uses the trailing 26-week "
       "share by weekday, so it never peeks at the planning week."),
    md("## 4 · Year over year and the holiday peak"),
    code("fig, ax = plt.subplots(figsize=(9, 3.6))\n"
         "for yr, c in [(2010, ps.SERIES[1]), (2011, ps.SERIES[0])]:\n"
         "    s = open_days.loc[f'{yr}-01-01':f'{yr}-12-10', 'units'].resample('W-SUN').sum()\n"
         "    ax.plot(s.index.isocalendar().week, s.values, color=c, label=str(yr))\n"
         "ps.thousands(ax); ax.set_xlabel('ISO week'); ax.set_ylabel('Units per week')\n"
         "ax.set_title('2011 tracks 2010 closely: the peak is repeatable')\n"
         "ax.legend(loc='upper left'); fig.savefig(FIGURES/'eda_yoy_weekly.png'); plt.show()\n"
         "pk = open_days.loc['2011-09-01':'2011-12-09', 'units']\n"
         "print(f\"2011 peak: max day {pk.max():,.0f} units on {pk.idxmax().date()}; Nov mean {open_days.loc['2011-11','units'].mean():,.0f} \"\n"
         "      f\"vs Jun mean {open_days.loc['2011-06','units'].mean():,.0f}\")"),
    md("## 5 · Day-to-day noise: why quantiles matter"),
    code("y = daily['units']\nerr = (y - y.shift(7))[daily['open'] & daily['open'].shift(7, fill_value=False)]\n"
         "rel = err / y.shift(7)\n"
         "print(f'Same-day-last-week error: median abs {rel.abs().median():.1%}, P90 of over-forecast gap {rel.quantile(.9):.1%}')\n"
         "fig, ax = plt.subplots(figsize=(7.5, 3.2))\n"
         "ax.hist(rel.clip(-1, 1.5)*100, bins=50, color=ps.SERIES[0], edgecolor=ps.SURFACE, linewidth=.6)\n"
         "ax.axvline(rel.quantile(.9)*100, color=ps.INK, lw=1, ls='--')\n"
         "ax.text(rel.quantile(.9)*100+3, ax.get_ylim()[1]*.85, 'P90', color=ps.INK2)\n"
         "ax.set_xlabel('Actual vs same day last week (%)'); ax.set_ylabel('Days')\n"
         "ax.set_title(f'One open day in ten runs {rel.quantile(.9):.0%}+ above the same day last week')\n"
         "fig.savefig(FIGURES/'eda_noise.png'); plt.show()"),
    md("## Takeaways for the model design\n\n"
       "| Finding | Design decision |\n|---|---|\n"
       "| Strong weekly cycle, Saturday closed | Seasonal-naive baseline; weekday features; known closure calendar |\n"
       "| Repeatable Sep to Nov ramp | Last-year ramp (`ly_ramp`, `ly_rel_day`) and day-of-year features in LightGBM; backtest spans the 2011 peak |\n"
       "| Wide right tail of daily errors | Quantile forecasts (P50, P90); staffing quantile is a decision, evaluated in step 6 |\n"
       "| ~50/50 arrival split by shift | Two-shift model with backlog carry-over between shifts |"),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
path = HERE / "01_eda.ipynb"
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
nbf.write(nb, path)
print("wrote", path)
