"""
Step 2: what happened overnight, before each ASX open.

For each ASX trading day t, the move in the S&P 500, the US VIX and AUD/USD
between the ASX close on the previous trading day and the ASX open on day t.

Lines up the US and currency data with the ASX trading days

For each ASX trading day it meausres how much the S&P, US VIX, and the AUD/USD moved between the previous close and the following open

Timing (Sydney time):
    4:00 pm  day t-1   ASX closes
    ~7-8 am  day t     US closes (session dated t-1 in New York)
    10:00 am day t     ASX opens
So every US close dated BEFORE day t is known at the open on day t.

"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data_raw")
CLEAN = Path("data_clean")


def load() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    asx = pd.read_csv(CLEAN / "asx_daily.csv", parse_dates=["date"], index_col="date")
    aud = pd.read_csv(CLEAN / "audusd.csv", parse_dates=["date"], index_col="date")["audusd"]
    sp = pd.read_csv(RAW / "sp500_2013_2026.csv", parse_dates=["Date"], index_col="Date")["Price"]
    vix = pd.read_csv(RAW / "vix_2013_2026.csv", parse_dates=["Date"], index_col="Date")["Price"]
    prices = {"dsp": sp.sort_index(), "dvix": vix.sort_index(), "daud": aud.sort_index()}
    return asx, prices


def known_before(p: pd.Series, days: pd.DatetimeIndex) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """For each day, the last value of p dated strictly BEFORE that day, and its date.

    searchsorted(side="left") finds where each day would slot into p's dates;
    one step back is the last date before it. NaN if there is none yet.
    """
    pos = np.searchsorted(p.index.values, days.values, side="left") - 1
    ok = pos >= 0 # delete any values for before the US market opens, there is nothing earlier which means these will stay empty at NaN
    vals = np.full(len(days), np.nan)
    vals[ok] = np.log(p.values[pos[ok]])
    dates = pd.DatetimeIndex(np.where(ok, p.index.values[np.clip(pos, 0, None)], np.datetime64("NaT", "ns")))
    return vals, dates


def overnight_moves(days: pd.DatetimeIndex, prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Log move in each price between the previous ASX close and this ASX open.

    move(t) = (last close known at open t) - (last close known at close t-1)
            = known_before(t) - known_before(t-1)
    After an ASX holiday, t-1 is the last trading day, so the move adds up
    every US session the ASX missed.

    Friday 18 December holds what happened between the ASX close on Thursday 17 December at 4 pm and the ASX open on Friday at 10 am - values are the US market moves (all inputs are form the US market such as the S&P and the US VIX)
    """
    out = pd.DataFrame(index=days)
    for name, p in prices.items():
        now, used = known_before(p, days)
        out[name] = now - np.roll(now, 1)          # today's known value minus yesterday's
        if name == "dsp":
            out["us_date"] = used                  # which US session fed this row (for checks)
    out.iloc[0, :] = np.nan                        # no previous ASX day for the first row
    return out



def check(x: pd.DataFrame, prices: dict[str, pd.Series]) -> None:
    sp = np.log(prices["dsp"])

    # 1. No look-ahead: the US session used is always dated before the ASX day
    assert (x["us_date"] < x.index).all(), "look-ahead: a US close dated on/after the ASX day"

    # 2. Weekends: Monday 14 Dec 2026 uses Friday 11 Dec's US session
    assert x.loc["2026-12-14", "us_date"] == pd.Timestamp("2026-12-11")

    # 3. Holidays: ASX shut Good Friday 3 Apr and Easter Monday 6 Apr 2026.
    #    Tuesday 7 Apr must add up the US sessions of Thu 2 Apr and Mon 6 Apr
    #    (US was shut on Good Friday).
    want = sp["2026-04-06"] - sp["2026-04-01"]
    assert abs(x.loc["2026-04-07", "dsp"] - want) < 1e-12, "holiday sessions not added up"

    # 4. Timing: the overnight S&P move should line up with the ASX day far more
    #    than the S&P session dated the same day (which closes after the ASX does)
    same_day = sp.diff().reindex(x.index)
    c_over, c_same = x["ret"].corr(x["dsp"]), x["ret"].corr(same_day)
    print(f"Correlation with the ASX day's return: overnight S&P {c_over:.2f}, "
          f"same-dated S&P {c_same:.2f}")
    assert c_over > c_same, "timing looks wrong: same-dated S&P fits better"


def build() -> pd.DataFrame:
    asx, prices = load()
    x = asx[["ret", "vix", "iv_var"]].join(overnight_moves(asx.index, prices))
    before = len(x)
    x = x.dropna()                  # early Jan 2013: the S&P file starts on 22 Jan
    print(f"Dropped {before - len(x)} early rows with no overnight data")
    check(x, prices)
    print(f"Correlation with the ASX day's return: AUD/USD {x['ret'].corr(x['daud']):.2f}, "
          f"US VIX {x['ret'].corr(x['dvix']):.2f}")
    return x


if __name__ == "__main__":
    x = build()
    x.to_csv(CLEAN / "asx_overnight.csv")
    print(x.tail(3))
    print(f"{len(x)} ASX days, {x.index[0].date()} to {x.index[-1].date()}. All checks passed.")