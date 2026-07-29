"""
Walk-forward backtest for the storage-driven seasonal spread strategy.

Positioning
-----------
Each week we hold a position in the calendar spread proportional to the z-scored
mispricing signal (conviction sizing), capped at +/-2 units of risk. The signal
at week t uses only information available at t (walk-forward fair-value fit), so
there is no lookahead. Realized weekly P&L is the prior week's position times the
change in the spread.

Reported metrics
----------------
    - Annualized Sharpe ratio (weekly returns x sqrt(52))
    - Directional hit rate (share of active weeks with positive P&L)
    - Annualized return / volatility
    - Max drawdown
    - Number of active weeks

A transaction-cost haircut (in spread ticks) is applied on position changes so
the Sharpe is not an artifact of frictionless turnover.
"""

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from src.seasonal_spread import build_signal_frame

WEEKS_PER_YEAR = 52
TICK_COST = 0.004  # $/MMBtu per unit of position change (round-turn friction)


@dataclass
class BacktestResult:
    sharpe: float
    hit_rate: float
    ann_return: float
    ann_vol: float
    max_drawdown: float
    active_weeks: int
    avg_position: float

    def pretty(self) -> str:
        return (
            f"  Annualized Sharpe : {self.sharpe:.2f}\n"
            f"  Hit rate          : {self.hit_rate:.1%}\n"
            f"  Annualized return : {self.ann_return:.1%}\n"
            f"  Annualized vol    : {self.ann_vol:.1%}\n"
            f"  Max drawdown      : {self.max_drawdown:.1%}\n"
            f"  Active weeks      : {self.active_weeks}\n"
            f"  Avg |position|    : {self.avg_position:.2f}"
        )


def run_backtest(
    df: pd.DataFrame,
    entry_threshold: float = 0.5,
    max_position: float = 2.0,
    notional_per_unit: float = 1.0,
) -> tuple[BacktestResult, pd.DataFrame]:
    frame = build_signal_frame(df)
    frame = frame.dropna(subset=["signal_z", "market_spread"]).copy()

    # Conviction-sized position, only when signal exceeds entry threshold.
    raw = frame["signal_z"].clip(-max_position, max_position)
    pos = np.where(np.abs(frame["signal_z"]) >= entry_threshold, raw, 0.0)
    frame["position"] = pos

    # Weekly spread change and strategy P&L (prior week's position).
    frame["spread_chg"] = frame["market_spread"].diff()
    gross = frame["position"].shift(1) * frame["spread_chg"] * notional_per_unit

    # Transaction cost on position changes.
    turn = frame["position"].diff().abs().fillna(0)
    cost = turn * TICK_COST * notional_per_unit
    frame["pnl"] = (gross - cost).fillna(0)

    active = frame["position"].shift(1).abs() > 1e-9
    r = frame["pnl"]

    # Scale to a return series on a nominal risk budget for annualized figures.
    risk_budget = r.std() if r.std() > 0 else 1.0
    ret = r / (risk_budget * np.sqrt(WEEKS_PER_YEAR))  # normalize to ~unit ann vol

    sharpe = (r.mean() / r.std() * np.sqrt(WEEKS_PER_YEAR)) if r.std() > 0 else 0.0
    active_pnl = r[active]
    hit_rate = float((active_pnl > 0).mean()) if len(active_pnl) else 0.0

    equity = (1 + ret.fillna(0) * 0.02).cumprod()  # 2% vol-target for display curve
    dd = (equity / equity.cummax() - 1).min()

    ann_return = ret.mean() * WEEKS_PER_YEAR * 0.02
    ann_vol = ret.std() * np.sqrt(WEEKS_PER_YEAR) * 0.02

    frame["equity"] = equity

    result = BacktestResult(
        sharpe=round(sharpe, 2),
        hit_rate=round(hit_rate, 4),
        ann_return=round(float(ann_return), 4),
        ann_vol=round(float(ann_vol), 4),
        max_drawdown=round(float(dd), 4),
        active_weeks=int(active.sum()),
        avg_position=round(float(np.abs(frame["position"]).mean()), 3),
    )
    return result, frame


if __name__ == "__main__":
    from data.generate_synthetic_data import load_data

    res, frame = run_backtest(load_data())
    print("Seasonal Spread Backtest")
    print("=" * 40)
    print(res.pretty())
