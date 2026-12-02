# Design doc: forecast-driven warehouse labor planning

**Status:** implemented · **Scope:** portfolio project, one fulfillment center, weekly planning

## 1. Problem

A fulfillment center runs four processes in sequence for outbound work (**pick → pack → ship**) plus inbound
**receive**. Each process has a productivity rate in units per labor hour (UPH). Every week, the site
lead decides how many associates to put on each **shift × process × day**, how much **overtime** to
authorize and how many **agency temps** to book, so that forecasted volume is handled at the lowest cost.

Two things make this hard:

1. **Volume is uncertain.** Staff to a median forecast and peaks create backlog; staff to a high
   forecast and you pay for idle hours. The choice of forecast quantile (P50 vs P90) is a business decision.
2. **Capacity is coupled.** Pack cannot work units that pick has not produced, headcount per shift
   is capped, temps are slower and more expensive, overtime is limited.

## 2. Goals and non-goals

**Goals**
- Daily volume forecast with P50 and P90 quantiles, backtested with rolling origins.
- A mixed-integer program that turns a forecast into a minimum-cost staffing plan.
- An honest evaluation: plans are executed against *actual* held-out demand and compared with a naive policy.
- A plain-English what-if assistant where **the LLM never produces numbers**.

**Non-goals**
- Individual rosters, skills, breaks, labor law compliance (handled by WFM tools downstream).
- Intraday (hourly) scheduling; we plan at shift granularity.
- Real labor data: none is public, so labor parameters are documented assumptions (README, `src/config.py`).

## 3. Data

| Input | Source | Notes |
|---|---|---|
| Demand | UCI Online Retail II (UK online gift wholesaler, Dec 2009 to Dec 2011, ~1.04M lines) | Cancellations, fees and postage removed; line quantity capped at 500 units (bulk pallet moves) |
| Shift split | Invoice timestamps | Units stamped before 13:00 are released to the day shift |
| Inbound volume | Assumption | Receipts equal outbound units of the same day (steady-state replenishment), arriving on the day shift |
| Labor parameters | Assumption | UPH, wages, caps, penalties; see the assumptions table |

## 4. Approach

1. **Forecast** (`src/forecast.py`): seasonal naive, ETS, LightGBM quantile regression with lag
   and calendar features. Direct 1 to 7 day horizon, rolling weekly origins, WAPE and P90 coverage.
2. **Optimize** (`src/optimize.py`): PuLP/CBC MILP over 7 days × 2 shifts × 4 processes with
   backlog flow balance; LP relaxation for shadow prices.
3. **Evaluate** (`src/evaluate.py`): fix each policy's planned headcount, replay actual demand
   shift by shift (overtime is decided at the end of each shift with no knowledge of later shifts),
   measure cost, idle paid hours and backlog.
4. **Assist** (`src/assistant.py`): Claude parses a question to validated JSON, the solver re-runs,
   Claude explains a facts table. A grounding check flags any number in the explanation that is not in the facts.

## 5. Success metrics

- Forecast: WAPE vs seasonal naive, P90 empirical coverage close to 90%.
- Plan: total weekly cost (labor + backlog penalty) vs naive staffing and vs a perfect-forecast oracle.
- Assistant: parse accuracy on a labeled prompt set; zero ungrounded numbers in explanations.

## 6. Risks

- Assumed labor parameters drive absolute dollar values; conclusions are reported as relative comparisons.
- 2 years of history gives only one prior holiday peak for the model to learn from.
- The replay assumes planned headcount shows up (no absenteeism).
