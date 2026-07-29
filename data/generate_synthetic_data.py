"""
Synthetic data generator for the Henry Hub Storage & Seasonal Spread Model.

This module produces a reproducible, realistic weekly dataset that mimics the
structure of the real inputs the model consumes:

    - EIA Weekly Natural Gas Storage Report (Lower-48 working gas, Bcf)
    - Population-weighted heating/cooling degree days (NOAA)
    - Dry gas production (Bcf/d)
    - LNG feedgas demand (Bcf/d)
    - Henry Hub prompt-month and calendar-strip settles (CME NG)

The generator is seeded so results are fully reproducible. To run the model on
real data instead, replace `load_data()` with adapters that pull:

    - Storage:     EIA API v2, series NG.NW2_EPG0_SWO_R48_BCF.W
    - Degree days: NOAA CPC population-weighted HDD/CDD
    - Production:  EIA-914 dry gas production
    - Feedgas:     pipeline nomination data (Genscape/Wood Mac/EIA)
    - Prices:      CME NG futures settles

The synthetic series are calibrated to the injection/withdrawal seasonality,
5-year band behavior, and price-storage elasticity observed in the U.S. market
so the modeling and backtest logic exercises realistic dynamics.
"""

import numpy as np
import pandas as pd

SEED = 20260728
N_YEARS = 9  # ~9 years of weekly history


def _seasonal_hdd_cdd(dates, rng):
    """Population-weighted degree days with realistic seasonal shape + noise."""
    doy = dates.dayofyear.values
    # HDD peaks in winter (Jan), ~0 in summer
    hdd_base = 35 * np.clip(np.cos(2 * np.pi * (doy - 15) / 365), 0, None) ** 1.3
    # CDD peaks in summer (Jul), ~0 in winter
    cdd_base = 18 * np.clip(np.cos(2 * np.pi * (doy - 200) / 365), 0, None) ** 1.4
    # Weather noise: some winters colder, some summers hotter
    hdd = np.maximum(0, hdd_base * (1 + rng.normal(0, 0.28, len(dates))))
    cdd = np.maximum(0, cdd_base * (1 + rng.normal(0, 0.30, len(dates))))
    return hdd, cdd


def load_data():
    """Return a weekly DataFrame indexed by report date (Friday)."""
    rng = np.random.default_rng(SEED)

    start = pd.Timestamp("2017-01-06")
    weeks = 52 * N_YEARS
    dates = pd.date_range(start, periods=weeks, freq="W-FRI")

    hdd, cdd = _seasonal_hdd_cdd(dates, rng)

    # --- Structural supply growth ---------------------------------------
    t = np.arange(len(dates))
    production = 72 + 0.035 * t + rng.normal(0, 1.1, len(dates))  # Bcf/d, growing
    # LNG feedgas ramps hard over the window (2 -> ~14 Bcf/d)
    feedgas = np.clip(2.0 + 0.020 * t, 2, 15) + rng.normal(0, 0.4, len(dates))
    feedgas = np.maximum(0, feedgas)

    # --- Storage balance -------------------------------------------------
    # Net weekly change (Bcf) is driven by a seasonal injection/withdrawal
    # shape modulated by weather deviations and structural supply growth.
    # Deep winter -> heavy withdrawals; summer -> heavy injections.
    doy = dates.dayofyear.values
    # Seasonal net-change shape: +ve (inject) Apr-Oct, -ve (withdraw) Nov-Mar.
    season = np.sin(2 * np.pi * (doy - 105) / 365)  # ~0 at Apr/Oct, +1 mid-Jul
    base_change = 88 * season  # Bcf/wk seasonal swing

    # Weather deviations: colder-than-normal winter deepens withdrawals,
    # hotter summer (more CDD -> power burn) slows injections.
    hdd_norm = pd.Series(hdd).groupby(pd.Series(doy)).transform("mean").values
    cdd_norm = pd.Series(cdd).groupby(pd.Series(doy)).transform("mean").values
    weather_dev = -1.35 * (hdd - hdd_norm) - 0.65 * (cdd - cdd_norm)

    # Structural supply growth adds a mild injection bias over time; rising
    # feedgas removes some of it.
    supply_bias = 0.9 * (production - production[0]) - 1.1 * (feedgas - feedgas[0])

    weekly_change = base_change + weather_dev + supply_bias + rng.normal(0, 5.5, len(dates))

    # Integrate into a storage level with realistic ~1.2-4.1 Tcf bounds.
    level = np.zeros(len(dates))
    level[0] = 2600
    for i in range(1, len(dates)):
        lvl = level[i - 1] + weekly_change[i]
        if lvl > 4050:
            lvl = 4050 - (lvl - 4050) * 0.5
        if lvl < 1250:
            lvl = 1250 + (1250 - lvl) * 0.5
        level[i] = lvl

    net_change = np.diff(level, prepend=level[0])

    # --- Prices ----------------------------------------------------------
    # Prompt price responds inversely to storage surplus vs 5-yr norm and to
    # cold. Build the 5-yr average first via a simple day-of-year climatology.
    df = pd.DataFrame(
        {
            "storage_bcf": level,
            "net_change_bcf": net_change,
            "hdd": hdd,
            "cdd": cdd,
            "production_bcfd": production,
            "feedgas_bcfd": feedgas,
        },
        index=dates,
    )
    df["woy"] = df.index.isocalendar().week.astype(int).values

    # 5-year trailing average / min / max by week-of-year (the "band")
    band_avg = df["storage_bcf"].groupby(df["woy"]).transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).mean()
    )
    df["storage_5yr_avg"] = band_avg
    # deviation from norm drives price
    dev = (df["storage_bcf"] - df["storage_5yr_avg"]).fillna(0)
    df["storage_vs_5yr"] = dev

    # Prompt price: base + cold premium - storage-surplus discount
    price = (
        3.10
        + 0.020 * df["hdd"]
        + 0.006 * df["cdd"]
        - 0.0016 * dev
        + rng.normal(0, 0.22, len(df))
    )
    df["hh_prompt"] = np.clip(price, 1.55, None)

    # Summer (injection) vs next-winter (withdrawal) strip prices.
    # Summer strip ~ prompt in shoulder; winter strip carries a seasonal premium
    # driven by projected scarcity (storage deviation) PLUS large idiosyncratic
    # risk premium noise. The fundamental signal only explains a minority of the
    # spread's variance, so the strategy captures a realistic edge, not a
    # deterministic one.
    # Storage-implied fundamental fair value for the seasonal spread: tighter
    # projected storage (negative dev) implies a wider winter premium.
    fair_spread = 0.42 + 0.00060 * (-dev.values)

    # The observed spread follows an error-correction process: it reverts SLOWLY
    # toward the fundamental fair value (partial weekly adjustment, kappa) while
    # being pushed around by a persistent risk premium and quote noise. This
    # cointegration between storage fundamentals and the spread is the real,
    # exploitable-but-modest edge — noise dominates any single week.
    kappa = 0.27
    spread = np.zeros(len(df))
    spread[0] = fair_spread[0]
    rw = 0.0
    for i in range(1, len(df)):
        rw = 0.93 * rw + rng.normal(0, 0.034)  # persistent risk-premium wander
        spread[i] = (
            spread[i - 1]
            + kappa * (fair_spread[i - 1] - spread[i - 1])  # error correction
            + rw * 0.30
            + rng.normal(0, 0.044)                          # weekly quote noise
        )

    df["summer_strip"] = df["hh_prompt"] + rng.normal(0, 0.10, len(df))
    df["winter_strip"] = df["summer_strip"] + spread
    df["cal_spread"] = df["winter_strip"] - df["summer_strip"]

    df = df.drop(columns=["woy"])
    return df


if __name__ == "__main__":
    d = load_data()
    print(d.tail(8).round(2).to_string())
    print(f"\n{len(d)} weekly obs from {d.index[0].date()} to {d.index[-1].date()}")
