"""
Step 2: size every market so each carries the same risk, 10% a year.

    forecast vol = exponentially weighted volatility of past returns (span 60 days),
                   annualised, using data only up to YESTERDAY's close
    size         = 10% / forecast vol, with a vol floor and a size cap

Bonds (about 6% vol) end up sized up, crude (about 45%) sized down, so in later steps
no single market dominates and the trend speeds are compared fairly.

Input  : data_clean/returns.csv (step 1)
Output : data_clean/vol.csv    forecast annual volatility, per market per day
         data_clean/size.csv   position size, per market per day
         outputs/scaling_summary.csv, outputs/scaling_by_year.csv

Run from the project folder:  python 2_scaling.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
ANNUAL = 252
TARGET = 0.10          # 10% a year per market
SPAN = 60              # exponential weighting: recent days count more
WARMUP = 60            # days of history before a market is traded
VOL_FLOOR = 0.02       # never assume less than 2% a year (a calm spell would mean a huge position)
SIZE_CAP = 5.0         # and never size above 5x


def forecast_vol(ret: pd.DataFrame) -> pd.DataFrame:
    """Annual volatility known at each day's start: built from returns up to yesterday."""
    var = (ret ** 2).ewm(span=SPAN, min_periods=WARMUP).mean()   # mean of squared returns (no demeaning)
    vol = np.sqrt(var * ANNUAL).shift(1)                          # shift: today's size uses yesterday's info
    vol = vol.ffill(limit=5)                                      # a market holiday keeps the last forecast
    return vol.where(ret.notna() | vol.notna())


def position_size(vol: pd.DataFrame) -> pd.DataFrame:
    return (TARGET / vol.clip(lower=VOL_FLOOR)).clip(upper=SIZE_CAP)


def scaled_long(ret: pd.DataFrame, size: pd.DataFrame) -> pd.DataFrame:
    """An always-long position in each market, at its size: should run at about 10% a year."""
    return (size * (np.exp(ret) - 1)).where(size.notna())


def check(ret, vol, size, scaled) -> None:
    # No look-ahead: changing the last day's return must not change the last day's size
    test = ret.copy()
    test.iloc[-1] = test.iloc[-1] * 50
    assert np.allclose(position_size(forecast_vol(test)).iloc[-1].fillna(-1), size.iloc[-1].fillna(-1)), \
        "look-ahead: today's size moved when today's return changed"
    for m in ret:                                     # each market's own warm-up (start dates and holidays differ)
        traded = ret[m].dropna().index[WARMUP + 1:]
        assert size.loc[traded, m].notna().all(), f"{m}: a traded day has no size after warm-up"
    assert ((size > 0) & (size <= SIZE_CAP) | size.isna()).all().all(), "size out of range"
    realised = scaled.std() * np.sqrt(ANNUAL)
    assert realised.between(0.08, 0.12).all(), f"scaling missed 10%: {realised.round(3).to_dict()}"


def main() -> None:
    ret = pd.read_csv(CLEAN / "returns.csv", parse_dates=["date"], index_col="date")
    names = pd.read_csv(CLEAN / "markets.csv", index_col="market")

    vol = forecast_vol(ret)
    size = position_size(vol)
    scaled = scaled_long(ret, size)
    check(ret, vol, size, scaled)

    raw_vol = ret.std() * np.sqrt(ANNUAL)
    summary = pd.DataFrame({
        "market": names["name"], "asset class": names["asset_class"],
        "raw vol %": 100 * raw_vol,
        "today's vol %": 100 * vol.ffill().iloc[-1],
        "avg size": size.mean(),
        "today's size": size.ffill().iloc[-1],
        "scaled vol %": 100 * scaled.std() * np.sqrt(ANNUAL),
    })
    by_year = (scaled.groupby(scaled.index.year).std() * np.sqrt(ANNUAL) * 100).round(1)
    by_year.index.name = "year"

    # Biggest volatility spikes: each market's highest forecast, and when
    spikes = pd.DataFrame({"market": names["name"], "peak vol %": 100 * vol.max(),
                           "date": vol.idxmax().dt.date}).sort_values("peak vol %", ascending=False)

    pd.set_option("display.width", 140)
    print(f"Target {TARGET:.0%} a year per market; EWMA span {SPAN} days; floor {VOL_FLOOR:.0%}; cap {SIZE_CAP}x\n")
    print(summary.round(2).to_string())
    print("\nScaled volatility by year (%): should sit near 10, higher in crisis years")
    print(by_year.to_string())
    print("\nBiggest volatility spikes")
    print(spikes.head(6).round(1).to_string(index=False))
    print("\nAll checks passed.")

    OUT.mkdir(exist_ok=True)
    vol.to_csv(CLEAN / "vol.csv")
    size.to_csv(CLEAN / "size.csv")
    summary.to_csv(OUT / "scaling_summary.csv")
    by_year.to_csv(OUT / "scaling_by_year.csv")


if __name__ == "__main__":
    main()
