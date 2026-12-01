# Forecast-driven warehouse labor planning with an AI assistant

Forecast daily order volume, decide how many associates to schedule per **shift × process × day** at minimum
cost, and let a site manager ask what-if questions in plain English.

**Headline results (31 held-out weeks, May to Dec 2011, plans replayed against actual demand):**

- The production forecast (ETS + LightGBM ensemble) cuts WAPE from **31.7%** (same day last week) to **25.5%**,
  with a calibrated P90 (covers **89%** of days).
- Staffing to that forecast instead of last week's volume lowers realized weekly cost from **$99.6k to $86.1k**
  (**$13.5k/week, 14%**).
- Staffing to **P80** rather than P50 is the cheapest policy: **$77.7k/week, $21.9k/week below naive**.
  P90 over-staffs: it buys back almost all late work but pays for 1,172 idle hours a week.
- **Forecast error is the largest avoidable cost.** A perfect forecast would run at $57.8k/week. Near today's
  accuracy each WAPE point costs about **$1.6k/week**, and improving WAPE from 31.7% to 25.5% is worth
  **$9.8k/week** on a controlled error curve ($13.5k realized).
- **Overtime flexibility is what makes median staffing workable:** at P50, removing overtime raises cost from
  $86.1k to $118.9k/week; at P90 it barely matters.
- The assistant turns *"What if volume is 40% higher next Friday and we can't hire temps?"* into validated JSON,
  re-solves, and explains the result. **The LLM never produces a number**; a grounding check enforces it.

![Forecast backtest](figures/forecast_backtest.png)

---

## 1. Problem

A fulfillment center runs **receive** (inbound) and **pick → pack → ship** (outbound). Each process has a
productivity rate in units per labor hour (UPH). Each week the site lead decides how many permanent
associates to put on each shift and process, how much overtime to authorize and how many agency temps to book,
so forecasted volume is handled at the lowest cost. Unfinished work carries over as backlog and is penalized.

The full design doc is in [docs/design_doc.md](docs/design_doc.md).

## 2. Data and assumptions

**Demand (real):** [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), all
transactions of a UK online gift wholesaler, Dec 2009 to Dec 2011, 1.04M invoice lines (CC BY 4.0).
Workload unit = one item unit. Cleaning ([src/data.py](src/data.py)): drop cancellations, returns, postage, fees
and non-product codes; cap line quantity at 500 units (P99.9; larger lines are pallet moves, not each-picks);
de-duplicate the 9 days where the source workbook's two sheets overlap.

**Labor parameters (assumed, not observed).** No public warehouse labor data exists, so these are plausible values
for a mid-size each-pick site, kept in one place ([src/config.py](src/config.py)). Dollar results scale with them;
the comparisons between policies are the point.

| Parameter | Value | Note |
|---|---|---|
| UPH: receive / pick / pack / ship | 220 / 95 / 140 / 380 units per labor hour | trained permanent associate |
| Shift length | 8 h paid | day 06:00–14:30, evening 14:30–23:00 |
| Permanent wage | $19.00/h | |
| Overtime premium | 1.5× ($28.50/h) | |
| Overtime cap | 2 h per worker per shift | |
| Agency temp rate | $24.00/h | agency markup |
| Temp productivity | 85% of a trained associate | |
| Permanent headcount cap | 50 day shift, 40 evening shift | |
| Temp cap | 15 per shift | |
| Minimum staffing | 1 lead per process per open shift | |
| Backlog penalty, outbound | $0.40 per unit per shift waiting | customer order late |
| Backlog penalty, inbound | $0.10 per unit per shift waiting | receipt not yet put away |
| End-of-week backlog penalty | $1.00 per unit | stops the plan pushing work past the horizon |
| Inbound volume | = outbound units of the same day, arriving on the day shift | steady-state replenishment |
| Shift split | orders stamped before 13:00 go to the day shift | trailing 26-week share by weekday |
| Closures | Saturdays and the Christmas shutdown, known in advance | site calendar |

## 3. What the data says ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb))

| | |
|---|---|
| ![](figures/eda_daily_series.png) | ![](figures/eda_yoy_weekly.png) |
| ![](figures/eda_day_of_week.png) | ![](figures/eda_hour_of_day.png) |

- **Weekly cycle:** Thursday is the heaviest day, Sunday runs at ~55% of a weekday, Saturday is closed.
- **Repeatable peak:** volume roughly doubles from September to late November in both years. This is a B2B gift
  wholesaler, so the peak is the pre-Christmas wholesale build, not a Black Friday spike.
- **Shift split:** about half the units arrive before 13:00; Friday skews to the day shift.
- **Noise:** one open day in ten runs 79%+ above the same day last week, which is why the plan needs quantiles.

## 4. Forecast ([src/forecast.py](src/forecast.py))

Direct 1–7 day forecasts from each Monday, every feature lagged ≥ 7 days, so no recursion and no leakage.

| Model | How | Quantiles |
|---|---|---|
| Seasonal naive | same weekday last week | empirical ratio quantiles, trailing 26 weeks |
| ETS | Holt-Winters, damped additive trend, additive weekly season | in-sample residual quantiles |
| LightGBM | quantile regression on log(units / trailing 28-day level); lags, rolling means, day-of-week, days-to-Christmas, last-year ramp ratio | one model per quantile + **conformalized** (CQR) on the 12 weeks before the origin |
| **Ensemble** (production) | mean of ETS and LightGBM quantiles | |

Predicting the ratio to the recent level, instead of raw units, lets the tree model handle the autumn ramp
it has never seen at that level. Without conformal calibration LightGBM's P90 only covered 75% of days.

**Rolling-origin backtest:** 31 weekly origins (2 May to 28 Nov 2011), 183 open days.

![](figures/forecast_wape.png)

| Model | WAPE | MAPE | Bias | P90 coverage | P90 pinball loss |
|---|---|---|---|---|---|
| Seasonal naive | 31.7% | 37.6% | −2.9% | 90% | 1,896 |
| ETS | 26.4% | 31.3% | −5.0% | 85% | 1,393 |
| LightGBM (conformalized) | 26.3% | 31.9% | −2.7% | 90% | 1,471 |
| **Ensemble** | **25.5%** | **30.7%** | −3.8% | 89% | **1,348** |

Honest reading: LightGBM alone only ties ETS on WAPE. It is better in the Oct–Nov ramp (Nov WAPE 17.8% vs 19.7%),
ETS is better in the flat summer, and averaging the two beats both. Daily volume for a wholesaler is lumpy
(a few large orders move a day by 30%+), so roughly 25% WAPE is near the floor for day-level forecasts
from this data.

## 5. Optimization model ([src/optimize.py](src/optimize.py))

Mixed-integer program in PuLP, solved with CBC (0.5% gap, typically under 1 s per week).

**Sets.** Processes $P=\{R,K,A,S\}$ (receive, pick, pack, ship). Periods $t \in T$ = (day, shift) in time
order, 14 per week; $O \subseteq T$ the open periods; $s(t)$ the shift of period $t$.

**Parameters.** $r_p$ UPH; $H$ shift hours; $w$, $w^{OT}=1.5w$, $w^{T}$ wages; $\eta$ temp efficiency;
$a_t$ outbound arrivals (forecast × shift split); $\iota_t$ inbound receipts; $N_s$ permanent cap per shift;
$M$ temp cap; $\bar o$ overtime hours per worker; $\pi_p$ backlog penalty per unit-period; $\pi^{end}$ terminal
penalty; $m$ minimum crew; $b_{p,0}$ opening backlog.

**Decision variables** (for $t \in O$): $x_{pt} \in \mathbb{Z}_+$ permanent associates, $y_{pt} \in \mathbb{Z}_+$
temps, $o_{pt} \ge 0$ overtime hours, $q_{pt} \ge 0$ units processed; for all $t$: $b_{pt} \ge 0$ backlog.

$$
\min \sum_{p \in P}\sum_{t \in O}\Big(w H x_{pt} + w^{OT} o_{pt} + w^{T} H y_{pt}\Big)
\;+\; \sum_{p \in P}\sum_{t \in T}\pi_p\, b_{pt} \;+\; \pi^{end}\sum_{p \in P} b_{p,|T|}
$$

subject to

$$
\begin{aligned}
&b_{R,t} = b_{R,t-1} + \iota_t - q_{R,t} && \text{receive}\\
&b_{K,t} = b_{K,t-1} + a_t - q_{K,t} && \text{pick}\\
&b_{A,t} = b_{A,t-1} + q_{K,t} - q_{A,t} && \text{pack only works what pick produced (flow balance)}\\
&b_{S,t} = b_{S,t-1} + q_{A,t} - q_{S,t} && \text{ship only works what pack produced}\\
&q_{pt} \le r_p\big(H x_{pt} + o_{pt} + \eta H y_{pt}\big) && \text{capacity} \times \text{productivity}\\
&o_{pt} \le \bar o\, x_{pt} && \text{overtime limit}\\
&\textstyle\sum_{p} x_{pt} \le N_{s(t)},\quad \sum_{p} y_{pt} \le M && \text{headcount and temp limits}\\
&x_{pt} \ge m \quad (t \in O); \qquad x_{pt}=y_{pt}=o_{pt}=q_{pt}=0 \quad (t \notin O)
\end{aligned}
$$

The hard requirement "capacity × productivity ≥ volume" is the special case $b_{pt}=0$; with the backlog
variables it becomes a priced trade-off, which is also what makes the problem always feasible when volume
exceeds every cap.

**Shadow prices.** A MILP has no duals, so the model is re-solved as its LP relaxation; the dual of each
headcount, temp and overtime constraint is the dollars saved per extra associate, temp or OT hour. The assistant
reports the largest as the bottleneck, alongside the caps that bind in the integer plan.

## 6. Does it work? Plans replayed against actual demand ([src/evaluate.py](src/evaluate.py))

For each of 31 held-out weeks, each policy builds a plan from its own forecast, using only data before the week.
The plan's headcount is then fixed and replayed **shift by shift against the actual volume and actual shift
split**. Overtime is called on the day only when work would otherwise wait (no foresight); unfinished work
carries over and is penalized; the realized end-of-week backlog is the next week's opening backlog.

![](figures/policy_costs.png)

| Policy | WAPE of staffed volume | Cost / week | Labor | Backlog penalty | Idle hours | OT hours | Late unit-days | vs naive |
|---|---|---|---|---|---|---|---|---|
| Naive: last week's volume | 31.7% | $99,597 | $64,833 | $34,764 | 357 | 346 | 39,381 | – |
| ETS P50 | 26.4% | $89,027 | $62,548 | $26,478 | 282 | 330 | 30,344 | −$10,571 |
| LightGBM P50 | 26.3% | $87,049 | $63,526 | $23,523 | 318 | 315 | 27,326 | −$12,548 |
| Ensemble P50 | 25.5% | $86,105 | $62,766 | $23,339 | 290 | 320 | 27,260 | −$13,492 |
| Ensemble P60 | 26.1% | $81,244 | $64,377 | $16,868 | 384 | 279 | 20,081 | −$18,353 |
| Ensemble P70 | 28.7% | $78,380 | $67,056 | $11,324 | 529 | 234 | 13,451 | −$21,217 |
| **Ensemble P80** | 34.2% | **$77,736** | $71,109 | $6,627 | 747 | 178 | 7,577 | **−$21,861** |
| Ensemble P90 | 48.7% | $82,188 | $79,665 | $2,522 | 1,172 | 106 | 2,745 | −$17,410 |
| Naive P90 | 77.4% | $93,958 | $89,752 | $4,206 | 1,567 | 105 | 3,916 | −$5,639 |
| Oracle (perfect forecast) | 0% | $57,767 | $56,964 | $803 | 69 | 116 | 281 | −$41,830 |

"Late unit-days" adds up outbound units still unshipped at the end of each day. "WAPE of staffed volume" for
P60–P90 is deliberately high: those policies staff above the median on purpose.

**Staffing quantile.** Higher quantiles trade idle hours for less late work. Total cost is lowest at P80 here.
That's the newsvendor logic: the critical ratio between the cost of a late unit and the cost of an idle hour
decides the quantile, and with these penalty settings it sits around P80.

![](figures/quantile_tradeoff.png)

**Cost of forecast error.** To isolate accuracy, each week is re-planned from an unbiased synthetic forecast
(actual × lognormal noise) at increasing noise levels and replayed against the truth.

![](figures/cost_of_error.png)

| WAPE | 0% | 3.9% | 7.8% | 11.7% | 15.6% | 19.5% | 23.4% | 31.2% |
|---|---|---|---|---|---|---|---|---|
| Cost above perfect forecast / week | $0 | $0.9k | $2.5k | $5.5k | $9.8k | $14.5k | $20.3k | $33.5k |

The curve is convex: small errors are absorbed by overtime and slack, large ones turn into backlog. Near the
ensemble's accuracy each WAPE point costs about **$1.6k per week**, and **improving WAPE from 31.7% to 25.5% saves
about $9.8k per week** on the curve. The realized saving between the real forecasts is larger ($13.5k) because
real errors are not the curve's idealized noise: they are correlated within a week (a whole week under-forecast
at once), mis-split between shifts, and the resulting backlog carries into the next week.

**Sensitivity: overtime and temp caps** (realized cost per week)

| Overtime cap (h per worker per shift) | 0 | 1 | **2** (base) | 3 | 4 |
|---|---|---|---|---|---|
| Ensemble P50 | $118.9k | $100.3k | $86.1k | $78.3k | $73.5k |
| Ensemble P90 | $87.5k | $83.8k | $82.2k | $81.5k | $81.4k |

| Temp cap (per shift) | 0 | 5 | **15** (base) | 30 |
|---|---|---|---|---|
| Ensemble P50 | $86.6k | $86.2k | $86.1k | $85.9k |
| Ensemble P90 | $78.6k | $79.4k | $82.2k | $84.9k |

![](figures/ot_sensitivity.png)

Overtime is flexible: it's called only when the work shows up. Temps are booked in advance and paid either way.
So a lean (P50) plan leans on overtime as its buffer and suffers badly without it, while a fat (P90) plan with
lots of temps mostly buys idle hours: P90 with **no** temps is cheaper than P90 with 15. A practical policy is
moderate quantile + generous overtime authority + few pre-booked temps.

## 7. AI assistant ([src/assistant.py](src/assistant.py))

```
manager question ──► Claude: question → Scenario JSON (structured output, schema-enforced)
                          │
                          ▼
                     code: validate ranges, resolve "next Friday" to a date in the planning week
                          │      (rejects e.g. +900% volume or 12 h overtime before anything runs)
                          ▼
                     code: apply to forecast + params ──► PuLP re-solve (baseline vs scenario)
                          │
                          ▼
                     code: facts table (costs, headcount by day, binding caps, shadow prices)
                          │
                          ▼
                     Claude: explain the facts ──► grounding check: every number in the text must
                                                    appear in the facts, else the template is shown
```

**Design rule: the LLM never produces numbers.** It only translates the request into a typed `Scenario`
(volume changes by day and shift, temp or headcount caps, overtime cap, productivity changes, wages, staffing
quantile, closures, plus an `unsupported` list for anything it cannot express) and explains a facts table that
code computed. Two guards back the rule up:

1. **Validation in code** before solving: ranges, units, empty selections. An invalid scenario is never solved.
2. **Grounding check** after explaining: every number in Claude's text is matched against the facts and the
   user's question. Any stray number withholds the LLM text and shows the deterministic explanation instead.

The model is `claude-opus-5-5` via the Anthropic SDK: `messages.parse` with a Pydantic schema for the
translation (effort low), plain text for the explanation (effort medium), and server-side refusal fallback on
both. **With no API key the app still works:** a rule-based parser and a templated explanation sit behind the same
interface.

**Evaluating the parser.** [tests/assistant_cases.json](tests/assistant_cases.json) holds 15 labeled questions.
A case passes only if every expected field matches *and* nothing extra was invented.
`python -m src.eval_assistant` scores Claude when a key is set. The rule-based fallback scores 15/15, but
those cases were also used to write its rules, so treat that as a regression test, not an accuracy estimate.

Example, week of 14 Nov 2011, staffing to P50, offline mode:

> **Q:** What if volume is 40% higher next Friday and we can't hire temps?
>
> **A:** Scenario: volume +40% on Fri; temps capped at 0 per shift on Fri. This raises the planned weekly cost
> from $87,271 to $104,882 (+$17,611, +20.2%). What moved: regular pay +$3,648, overtime +$5,112, temps −$2,496,
> backlog penalty +$11,347. Fri 18 Nov: volume 29,153 to 40,814 units, permanent 80 to 90, temps 11 to 0,
> overtime 11 to 170 hours. Sun 20 Nov: permanent 57 to 71 … Bottleneck: the overtime cap (receive) on Fri 18 Nov
> day; +1 OT hour per worker would save about $1,217.

## 8. Run it

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py          # download data, EDA, backtest, evaluation, figures, tests (~30 min, mostly the sensitivity sweeps)
$env:ANTHROPIC_API_KEY = "..."           # optional: use Claude in the assistant
.venv\Scripts\python -m streamlit run app.py
```

The app has four tabs: the forecast with its P50–P90 band (pick any backtest week), the staffing plan with binding
limits and shadow prices, the what-if chat, and the evaluation results. Sliders change the overtime and temp caps and
the staffing quantile.

```
data/            raw (downloaded, git-ignored) and processed daily series
docs/            design doc
notebooks/       01_eda.ipynb (built and executed by build_notebooks.py)
src/             data.py, forecast.py, optimize.py, evaluate.py, assistant.py, eval_assistant.py, report.py
tests/           unit tests (synthetic data, no key needed) and the labeled assistant prompts
results/         backtest forecasts, policy and sensitivity tables
figures/         every chart in this README
app.py           Streamlit app
```

## 9. Limitations

- **Labor parameters are assumptions.** Absolute dollars move with them; the ranking of policies and the shape of
  the quantile trade-off are the robust findings. The backlog penalty in particular sets the best quantile.
- **Inbound is a proxy** (receipts = same-day outbound units). A real site would forecast inbound from purchase orders.
- **One demand source, two years.** The models have seen exactly one prior holiday peak; the 2011 peak is the hardest
  part of the backtest. The data is a UK B2B wholesaler, not a marketplace like Amazon.
- **The replay is idealized:** planned headcount always shows up (no absenteeism), associates don't move between
  processes mid-shift, and productivity is constant within a shift.
- **Daily granularity, two shifts.** No intraday arrival curve, breaks or wave planning; those belong in a
  downstream scheduling tool.
- **The assistant's LLM path was not run in this repo's evaluation** (no API key on the build machine);
  the offline path and a mocked client are covered by tests. Run `python -m src.eval_assistant` with a key to score it.
