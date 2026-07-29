"""
Entry point: build the storage view, generate the seasonal spread signal, run
the walk-forward backtest, and write summary outputs to ./outputs.

Usage:
    python run.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.generate_synthetic_data import load_data
from src.storage_model import add_five_year_band, project_end_of_injection_carryout
from src.backtest import run_backtest

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)


def main() -> None:
    df = load_data()

    # 1) Current storage picture vs 5-year band
    band = add_five_year_band(df)
    latest = band.dropna(subset=["band_avg"]).iloc[-1]
    print("Latest storage snapshot")
    print(f"  as of            : {band.index[-1].date()}")
    print(f"  working gas      : {latest['storage_bcf']:,.0f} Bcf")
    print(f"  5-yr avg         : {latest['band_avg']:,.0f} Bcf")
    print(f"  surplus vs 5-yr  : {latest['surplus_bcf']:+,.0f} Bcf "
          f"({latest['surplus_z']:+.1f} sigma)")

    # 2) Backtest
    res, frame = run_backtest(df, entry_threshold=0.5)
    print("\nSeasonal Spread Strategy — walk-forward backtest")
    print("=" * 48)
    print(res.pretty())

    with open(OUT / "backtest_metrics.json", "w") as f:
        json.dump({k: v for k, v in res.__dict__.items()}, f, indent=2)

    # 3) Charts -----------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(11, 12))

    b = band.dropna(subset=["band_avg"])
    axes[0].plot(b.index, b["storage_bcf"], color="#0b7285", lw=1.4, label="Working gas")
    axes[0].plot(b.index, b["band_avg"], color="#adb5bd", lw=1.0, ls="--", label="5-yr avg")
    axes[0].fill_between(b.index, b["band_min"], b["band_max"], color="#dee2e6",
                         alpha=0.5, label="5-yr min/max")
    axes[0].set_title("Lower-48 Working Gas Storage vs 5-Year Band")
    axes[0].set_ylabel("Bcf")
    axes[0].legend(loc="upper left", fontsize=8)

    f2 = frame.dropna(subset=["fair_spread"])
    axes[1].plot(f2.index, f2["market_spread"], color="#495057", lw=1.1, label="Market spread")
    axes[1].plot(f2.index, f2["fair_spread"], color="#e8590c", lw=1.3,
                 label="Storage-implied fair value")
    axes[1].set_title("Winter–Summer Calendar Spread: Market vs Fundamental Fair Value")
    axes[1].set_ylabel("$/MMBtu")
    axes[1].legend(loc="upper left", fontsize=8)

    axes[2].plot(frame.index, frame["equity"], color="#2b8a3e", lw=1.4)
    axes[2].set_title(f"Strategy Equity Curve  (Sharpe {res.sharpe:.2f}, "
                      f"hit {res.hit_rate:.0%})")
    axes[2].set_ylabel("Growth of $1 (vol-targeted)")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "storage_seasonal_spread.png", dpi=120)
    print(f"\nSaved charts and metrics to {OUT}/")


if __name__ == "__main__":
    main()
