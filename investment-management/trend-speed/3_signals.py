"""
Step 3: a trend signal for every market at five speeds.

Each signal is a moving-average crossover on the market's (log) price:

    raw      = fast EWMA of price - slow EWMA of price
    signal   = raw / recent price volatility       (so a 1% move in bonds and crude compare)
               x a scalar that makes the average |signal| = 1, set from past data only
               capped at +/-2                       (one wild day can't create a huge position)

    speed       fast / slow (days)    reacts within roughly
    very fast       2 / 8               2 weeks
    fast            4 / 16              1 month
    medium          8 / 32              2 months
    slow           16 / 64              3-4 months
    very slow      32 / 128             6-12 months

Positive = trending up (go long), negative = trending down (go short). The signal at
day t's close uses prices up to t; step 4 trades it from day t+1, so there is no look-ahead.

Input  : data_clean/returns.csv (step 1)
Output : data_clean/signals.csv          long table: date, market, speed, signal
         outputs/signals_summary.csv, outputs/signals_correlation.csv

Run from the project folder:  python 3_signals.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
SPEEDS = {"very fast": (2, 8), "fast": (4, 16), "medium": (8, 32), "slow": (16, 64), "very slow": (32, 128)}
VOL_SPAN = 36          # price volatility used to normalise the crossover
CAP = 2.0              # largest signal allowed
WARMUP = 128           # slowest average needs this much history before signals count


def log_price(ret: pd.DataFrame) -> pd.DataFrame:
    """A price index built from the cleaned returns (so roll jumps stay removed)."""
    return ret.fillna(0).cumsum().where(ret.ffill().notna())


def raw_signal(lp: pd.Series, fast: int, slow: int) -> pd.Series:
    """Crossover divided by recent daily price volatility, using prices up to each day."""
    lp = lp.dropna()
    cross = lp.ewm(span=fast).mean() - lp.ewm(span=slow).mean()
    vol = lp.diff().ewm(span=VOL_SPAN).std()
    out = cross / vol
    out.iloc[:WARMUP] = np.nan
    return out


def scale_and_cap(raw: pd.DataFrame) -> pd.DataFrame:
    """Scale so the average |signal| is 1, using only the past (an expanding average), then cap."""
    past_abs = raw.abs().stack().groupby(level=0).mean()          # cross-market average each day
    scalar = 1 / past_abs.expanding(min_periods=60).mean().shift(1)
    return raw.mul(scalar, axis=0).clip(-CAP, CAP)


def build(ret: pd.DataFrame) -> dict[str, pd.DataFrame]:
    lp = log_price(ret)
    out = {}
    for speed, (fast, slow) in SPEEDS.items():
        raw = pd.DataFrame({m: raw_signal(lp[m], fast, slow) for m in ret}).reindex(ret.index)
        out[speed] = scale_and_cap(raw)
    return out


def check(ret: pd.DataFrame, sig: dict[str, pd.DataFrame]) -> None:
    # No look-ahead: changing the LAST 50 days' returns must not change any earlier signal
    test = ret.copy()
    test.iloc[-50:] = test.iloc[-50:] * -3
    sig2 = build(test)
    for speed in SPEEDS:
        a, b = sig[speed].iloc[:-50], sig2[speed].iloc[:-50]
        assert np.allclose(a.fillna(0), b.fillna(0)), f"look-ahead in {speed}"
    for speed, s in sig.items():
        assert s.abs().max().max() <= CAP + 1e-9, f"{speed} breaks the cap"
        assert 0.6 < s.abs().stack().mean() < 1.4, f"{speed}: average |signal| far from 1"


def turnover(s: pd.DataFrame) -> float:
    """Average daily change in signal: how much trading a speed needs."""
    return float(s.diff().abs().stack().mean())


def main() -> None:
    ret = pd.read_csv(CLEAN / "returns.csv", parse_dates=["date"], index_col="date")
    names = pd.read_csv(CLEAN / "markets.csv", index_col="market")["name"]
    sig = build(ret)
    check(ret, sig)

    summary = pd.DataFrame({
        "avg |signal|": {k: s.abs().stack().mean() for k, s in sig.items()},
        "% of time long": {k: 100 * (s.stack() > 0).mean() for k, s in sig.items()},
        "% of time at cap": {k: 100 * (s.abs().stack() >= CAP - 1e-9).mean() for k, s in sig.items()},
        "daily turnover": {k: turnover(s) for k, s in sig.items()},
        "avg days held": {k: 2 / max(turnover(s), 1e-9) for k, s in sig.items()},
    })
    # How alike the speeds are: correlation of signals, pooled across markets
    stacked = pd.DataFrame({k: s.stack() for k, s in sig.items()}).dropna()
    corr = stacked.corr()

    today = pd.DataFrame({k: s.ffill().iloc[-1] for k, s in sig.items()})
    today.index = [names[m] for m in today.index]

    pd.set_option("display.width", 140)
    print(f"{len(SPEEDS)} speeds x {ret.shape[1]} markets; signals from "
          f"{min(s.first_valid_index() for s in sig.values()).date()} to {ret.index[-1].date()}\n")
    print(summary.round(2).to_string())
    print("\nCorrelation between speeds (neighbours should be close, extremes far apart)")
    print(corr.round(2).to_string())
    print(f"\nSignals at the latest close ({ret.index[-1].date()}): + = trending up, - = down")
    print(today.round(2).to_string())
    print("\nAll checks passed.")

    long = pd.concat({k: s.rename_axis("date").stack().rename("signal") for k, s in sig.items()},
                     names=["speed", "date", "market"]).reset_index()[["date", "market", "speed", "signal"]]
    long.to_csv(CLEAN / "signals.csv", index=False)
    OUT.mkdir(exist_ok=True)
    summary.to_csv(OUT / "signals_summary.csv")
    corr.to_csv(OUT / "signals_correlation.csv")


if __name__ == "__main__":
    main()
