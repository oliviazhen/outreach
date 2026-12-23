"""
Step 1: load and clean the raw Investing.com downloads.

Input  (data_raw/):   asx200_2013_2026.csv, asxvix_2013_2026.csv, audusd_2013_2026.csv
Output (data_clean/): asx_daily.csv   one row per ASX trading day:
                                      close, ret, vix, iv_var
                      audusd.csv      AUD/USD close on its own (New York) dates

Run from the project folder:  python 1_cleaning.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data_raw")
CLEAN = Path("data_clean")
ANNUAL = 252                      # trading days in a year
# Today's session isn't finished, so anything dated today (Sydney time) is dropped
TODAY = pd.Timestamp.now(tz="Australia/Sydney").normalize().tz_localize(None)


def read_investing(path: Path) -> pd.Series:
    """Closing price ('Price') indexed by date, oldest first, today's row removed."""
    d = pd.read_csv(path, thousands=",")          # "8,851.70" -> 8851.70
    d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")   # MONTH first
    s = d.set_index("Date")["Price"].astype(float).sort_index()
    if s.index.duplicated().any():
        raise ValueError(f"{path.name}: duplicate dates")
    return s[s.index < TODAY]


def clean_vix(vix: pd.Series) -> pd.Series:
    """Fix the one clear error in the ASX 200 VIX.

    On 12 Mar 2020 the VIX reads ~23, down 36% on a day the ASX fell 7.4%,
    then jumps back to ~42. That can't be right, so the value is replaced by
    the average of the days either side. 

    Likely cause (not confirmed): the pandemic was declared the day before - when markets panic, option quotes can disappear
    The VIX only uses options prices which have bids
    """
    v = vix.copy()
    bad = pd.DatetimeIndex(["2020-03-12"])
    v.loc[v.index.isin(bad)] = np.nan # blank out the bad values
    v = v.interpolate(limit=1) # one gap means we fill in the remainder with the average of both values
    print(f"VIX: replaced {len(bad)} bad value(s); "
          f"{int((vix == vix.shift()).sum())} repeated values left as they are")
    return v


def build_daily() -> tuple[pd.DataFrame, pd.Series]:
    asx = read_investing(RAW / "asx200_2013_2026.csv")
    vix = clean_vix(read_investing(RAW / "asxvix_2013_2026.csv"))
    aud = read_investing(RAW / "audusd_2013_2026.csv")
    # FX reopens on Sunday evening (New York time); that partial row isn't a full session
    aud = aud[aud.index.dayofweek < 5]

    # The ASX "Open" column is NOT read: it equals yesterday's close on ~94%
    # of days, so it can't show the overnight gap.

    # Realigns the VIX with ASX trading days: drop VIX rows on days the ASX was closed (weekends, holidays)
    vix_on_asx = vix.reindex(asx.index)

    # Fill any ASX trading day missing a VIX value with the day before (max 1 day)
    missing = int(vix_on_asx.isna().sum())
    vix_on_asx = vix_on_asx.ffill(limit=1)
    dropped = len(vix.index.difference(asx.index))
    print(f"VIX: dropped {dropped} closed-day rows; filled {missing} missing trading day(s)")

    d = pd.DataFrame({"close": asx, "vix": vix_on_asx})
    d["ret"] = np.log(d["close"]).diff()                    # close to close
    d["iv_var"] = (d["vix"] / 100) ** 2 / ANNUAL            # expected daily variance
    d = d.dropna()                                          # first day has no return
    d.index.name = "date"
    aud.index.name = "date"
    return d[["close", "ret", "vix", "iv_var"]], aud.rename("audusd")


def check(d: pd.DataFrame, aud: pd.Series) -> None:
    assert d.index.is_monotonic_increasing and d.index.is_unique
    assert d.index[0] < pd.Timestamp("2013-02-01"), "should start in Jan 2013"
    assert d.index[-1] < TODAY, "today's unfinished row should be gone"
    assert not d.isna().any().any(), "missing values left"
    covid = np.exp(d.loc["2020-03-16", "ret"]) - 1
    assert abs(covid - (-0.097)) < 0.005, f"16 Mar 2020 should be about -9.7%, got {covid:.1%}"
    assert 50 < d["vix"].max() < 56 and d["vix"].idxmax().strftime("%Y-%m") == "2020-03"
    assert d["ret"].corr(d["vix"].pct_change()) < 0, "VIX should rise when the market falls"
    assert aud.between(0.5, 1.2).all(), "AUD/USD outside a sensible range"
    assert aud.index.dayofweek.max() <= 4, "AUD/USD should be weekdays only"


if __name__ == "__main__":
    daily, aud = build_daily()
    check(daily, aud)
    CLEAN.mkdir(exist_ok=True)
    daily.to_csv(CLEAN / "asx_daily.csv")
    aud.to_csv(CLEAN / "audusd.csv")
    print(daily.tail(3))
    print(f"ASX: {len(daily)} trading days, {daily.index[0].date()} to {daily.index[-1].date()}")
    print(f"AUD/USD: {len(aud)} days, {aud.index[0].date()} to {aud.index[-1].date()}")
    print("All checks passed.")
