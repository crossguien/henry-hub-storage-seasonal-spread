"""
Seasonal spread signal engine.

Trade thesis
------------
The summer/winter calendar spread (winter strip - summer strip) is the market's
price of seasonal scarcity risk. Fundamentally, that spread should be a function
of *projected end-of-injection carryout*:

    - Low projected carryout (tight)  -> higher winter scarcity risk -> spread
      should be WIDE. If the market is quoting it too narrow, BUY the spread.
    - High projected carryout (loose) -> ample winter supply -> spread should be
      NARROW. If the market is quoting it too wide, SELL the spread.

We estimate the fundamental fair-value spread from a trailing regression of the
realized spread on the carryout-surplus signal (fit only on past data, so the
backtest is walk-forward with no lookahead). The trade signal is the gap between
fair value and the market quote, z-scored and turned into a conviction-sized
position.
"""

import numpy as np
import pandas as pd

from src.storage_model import add_five_year_band, project_end_of_injection_carryout


def build_signal_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assemble the weekly signal frame: carryout surplus projection + market
    spread + fundamental fair-value estimate (walk-forward) + z-scored signal.
    """
    band = add_five_year_band(df)

    # Carryout surplus projected at each week (only uses data up to that week).
    surplus = []
    for ts in band.index:
        try:
            proj = project_end_of_injection_carryout(df.loc[:ts], ts)
            surplus.append(proj.carryout_surplus)
        except Exception:
            surplus.append(np.nan)
    band["carryout_surplus"] = surplus

    # Standardize the fundamental driver on a trailing window.
    band["carryout_z"] = (
        band["carryout_surplus"]
        - band["carryout_surplus"].rolling(52, min_periods=20).mean()
    ) / band["carryout_surplus"].rolling(52, min_periods=20).std()

    band["market_spread"] = df["cal_spread"]

    # Walk-forward fair value: regress market_spread on carryout_z using only
    # data available up to t-1. Fair value = intercept + beta * carryout_z(t).
    fair = np.full(len(band), np.nan)
    x = band["carryout_z"].values
    y = band["market_spread"].values
    for i in range(len(band)):
        if i < 60:
            continue
        xi, yi = x[:i], y[:i]
        m = ~(np.isnan(xi) | np.isnan(yi))
        if m.sum() < 40:
            continue
        # tighter storage (negative surplus/z) -> wider spread, so beta<0 expected
        b1, b0 = np.polyfit(xi[m], yi[m], 1)
        fair[i] = b0 + b1 * x[i]
    band["fair_spread"] = fair

    # Mispricing = fair - market. Positive => market too cheap => buy spread.
    band["mispricing"] = band["fair_spread"] - band["market_spread"]
    band["signal_z"] = (
        band["mispricing"] - band["mispricing"].rolling(52, min_periods=20).mean()
    ) / band["mispricing"].rolling(52, min_periods=20).std()

    return band


if __name__ == "__main__":
    from data.generate_synthetic_data import load_data

    frame = build_signal_frame(load_data())
    cols = ["carryout_surplus", "market_spread", "fair_spread", "mispricing", "signal_z"]
    print(frame[cols].dropna().tail(10).round(3).to_string())
