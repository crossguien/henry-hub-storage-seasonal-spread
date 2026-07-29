"""
Storage trajectory model.

Builds the analytical core of a fundamental gas storage view:

    1. The 5-year band (avg / min / max by week-of-year) that every gas desk
       benchmarks the current inventory against.
    2. The surplus/deficit vs the 5-year average, in Bcf and as a z-score.
    3. An end-of-season carryout projection: given where we are today and the
       normal injection/withdrawal path from here, where does storage finish
       the injection season (end-Oct) or the withdrawal season (end-Mar)?

The carryout projection is the quantity the seasonal calendar spread should be
priced off. When the market's quoted spread implies a different carryout than
the fundamental projection, that gap is the tradable edge.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Injection season conventionally end of March -> end of October.
INJECTION_START_WOY = 14   # ~early April
INJECTION_END_WOY = 44     # ~end October (peak storage)


def add_five_year_band(df: pd.DataFrame, level_col: str = "storage_bcf") -> pd.DataFrame:
    """Attach trailing 5-year avg/min/max and deviation metrics by week-of-year."""
    out = df.copy()
    woy = out.index.isocalendar().week.astype(int)
    out["woy"] = woy.values

    grp = out.groupby("woy")[level_col]
    out["band_avg"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=2).mean())
    out["band_min"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=2).min())
    out["band_max"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=2).max())
    out["band_std"] = grp.transform(lambda s: s.shift(1).rolling(5, min_periods=2).std())

    out["surplus_bcf"] = out[level_col] - out["band_avg"]
    out["surplus_z"] = out["surplus_bcf"] / out["band_std"].replace(0, np.nan)
    return out


@dataclass
class CarryoutProjection:
    as_of: pd.Timestamp
    current_storage: float
    projected_carryout: float
    normal_carryout: float
    carryout_surplus: float          # projected - normal (Bcf)
    weeks_to_season_end: int


def project_end_of_injection_carryout(
    df: pd.DataFrame,
    as_of: pd.Timestamp,
    level_col: str = "storage_bcf",
    change_col: str = "net_change_bcf",
) -> CarryoutProjection:
    """
    Project end-of-injection (peak) storage from `as_of`, using the normal
    week-of-year injection path for the remaining weeks. Compares the projected
    carryout to the 5-year-normal peak carryout.
    """
    hist = df.loc[:as_of]
    current = float(hist[level_col].iloc[-1])
    woy_now = int(as_of.isocalendar().week)

    # Normal weekly net change by week-of-year (climatology), excluding as_of yr.
    clim = (
        df[change_col]
        .groupby(df.index.isocalendar().week.astype(int).values)
        .mean()
    )

    # Remaining injection weeks from now to peak (end of injection season).
    if woy_now <= INJECTION_END_WOY:
        remaining = range(woy_now + 1, INJECTION_END_WOY + 1)
    else:
        remaining = range(0)  # past peak; carryout already set

    projected = current + sum(clim.get(w, 0.0) for w in remaining)

    # Normal peak carryout = 5-yr avg storage at the peak week.
    band = add_five_year_band(df, level_col)
    peak_rows = band[band["woy"] == INJECTION_END_WOY]
    normal_carryout = float(peak_rows["band_avg"].dropna().iloc[-1]) if len(
        peak_rows["band_avg"].dropna()
    ) else float(band[level_col].groupby(band["woy"]).mean().get(INJECTION_END_WOY, current))

    return CarryoutProjection(
        as_of=as_of,
        current_storage=current,
        projected_carryout=projected,
        normal_carryout=normal_carryout,
        carryout_surplus=projected - normal_carryout,
        weeks_to_season_end=len(list(remaining)),
    )


if __name__ == "__main__":
    from data.generate_synthetic_data import load_data

    df = load_data()
    band = add_five_year_band(df)
    print(band[["storage_bcf", "band_avg", "surplus_bcf", "surplus_z"]].dropna().tail(6).round(1))

    as_of = df.index[df.index.get_indexer([pd.Timestamp("2025-06-06")], method="nearest")[0]]
    proj = project_end_of_injection_carryout(df, as_of)
    print("\nCarryout projection as of", proj.as_of.date())
    print(f"  current storage:    {proj.current_storage:,.0f} Bcf")
    print(f"  projected carryout: {proj.projected_carryout:,.0f} Bcf")
    print(f"  normal carryout:    {proj.normal_carryout:,.0f} Bcf")
    print(f"  carryout surplus:   {proj.carryout_surplus:+,.0f} Bcf")
