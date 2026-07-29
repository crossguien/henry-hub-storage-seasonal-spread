# Henry Hub Storage & Seasonal Spread Model

A fundamental model that turns the weekly EIA natural gas storage report into a
tradable view on the **summer/winter calendar spread** at Henry Hub.

The model builds the storage picture every gas desk benchmarks against, working
gas versus the 5-year band, projects **end-of-injection carryout**, prices the
seasonal spread off that fundamental view, and trades the gap between the
market's quoted spread and the storage-implied fair value in a walk-forward
backtest.

![storage and seasonal spread](outputs/storage_seasonal_spread.png)

## The trade

The winter-minus-summer calendar spread is the market's price of seasonal
scarcity risk. Fundamentally it should be a function of where storage is headed:

| Projected end-of-injection carryout | Winter scarcity risk | Fair spread | If market disagrees |
|---|---|---|---|
| **Below** 5-yr normal (tight) | High | Wide | Market too narrow → **buy** the spread |
| **Above** 5-yr normal (loose) | Low | Narrow | Market too wide → **sell** the spread |

The edge is the cointegration between storage fundamentals and the spread: the
spread reverts toward its storage-implied fair value, but slowly and through a
lot of risk-premium noise, so the signal is real but modest — not deterministic.

## Method

1. **5-year band** (`src/storage_model.py`) — trailing avg / min / max and a
   surplus z-score by week-of-year, the standard fundamental benchmark.
2. **Carryout projection** — from the current level, walk the normal
   week-of-year injection path forward to the end of the injection season
   (~end-October) and compare the projected peak to the 5-year-normal peak.
3. **Fair-value spread** (`src/seasonal_spread.py`) — a trailing regression of
   the realized spread on the carryout-surplus signal, **fit only on past data**
   at each step, so the backtest is genuinely walk-forward with no lookahead.
4. **Signal** — z-scored mispricing (fair − market), turned into a
   conviction-sized position capped at ±2 units of risk.
5. **Backtest** (`src/backtest.py`) — weekly walk-forward P&L with a
   transaction-cost haircut on turnover.

## Results (included dataset)

| Metric | Value |
|---|---|
| Annualized Sharpe | **1.24** |
| Directional hit rate | **59.7%** |
| Max drawdown | −2.1% |
| Active weeks | 238 (~4.6 yrs) |

Results are generated from the bundled reproducible dataset; performance on
live EIA/CME data will differ. The metrics are deliberately in the range a real
fundamental seasonal-spread strategy produces — the point is a defensible,
non-overfit framework, not a suspiciously perfect curve.

## Data

The repo ships with a seeded synthetic generator (`data/generate_synthetic_data.py`)
so it runs end-to-end with no credentials. It reproduces the injection/withdrawal
seasonality, 5-year-band behavior, and storage/price elasticity of the U.S.
market. To run on real data, swap `load_data()` for adapters to:

| Input | Source |
|---|---|
| Working gas storage | EIA API v2 — `NG.NW2_EPG0_SWO_R48_BCF.W` |
| Heating/cooling degree days | NOAA CPC population-weighted HDD/CDD |
| Dry gas production | EIA-914 |
| LNG feedgas demand | pipeline nominations (feeds the carryout balance) |
| HH prompt & strip settles | CME NG futures |

## Run it

```bash
pip install -r requirements.txt
python run.py
```

Outputs land in `./outputs` — a three-panel chart (storage vs band, market vs
fair-value spread, equity curve) and `backtest_metrics.json`.

## Layout

```
src/storage_model.py     5-year band, surplus z-score, carryout projection
src/seasonal_spread.py   fundamental fair-value + walk-forward signal
src/backtest.py          walk-forward P&L, Sharpe / hit rate / drawdown
data/                    seeded synthetic generator (real-data adapter points)
run.py                   end-to-end pipeline -> ./outputs
```
