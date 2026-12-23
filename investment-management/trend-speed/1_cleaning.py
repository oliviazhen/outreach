"""
Step 1: load and clean the 12 Investing.com downloads into one table of daily returns.

Input  (data_raw/):   es, nikkei, spi, stoxx, ty, bund, gold, crude, copper, aud, jpy, eur (.csv)
Output (data_clean/): returns.csv   one column of daily log returns per market (NaN = no trading)
                      markets.csv   each market's name and asset class

Run from the project folder:  python 1_cleaning.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data_raw")
CLEAN = Path("data_clean")
TODAY = pd.Timestamp.now(tz="Australia/Sydney").normalize().tz_localize(None)

# file -> (name, asset class)
MARKETS = {
    "es":     ("S&P 500",           "Equities"),
    "nikkei": ("Nikkei 225",        "Equities"),
    "spi":    ("ASX 200 (SPI)",     "Equities"),
    "stoxx":  ("Euro Stoxx 50",     "Equities"),
    "ty":     ("US 10-year T-Note", "Bonds"),
    "bund":   ("Euro Bund",         "Bonds"),
    "gold":   ("Gold (spot)",       "Commodities"),
    "crude":  ("WTI crude",         "Commodities"),
    "copper": ("Copper",            "Commodities"),
    "aud":    ("AUD/USD (spot)",    "Currencies"),
    "jpy":    ("Japanese yen",      "Currencies"),
    "eur":    ("EUR/USD (spot)",    "Currencies"),
}

# Known bad prints: replaced by the average of the days either side
BAD_PRINTS = {"spi": ["2025-01-14"]}     # reads 7,098 between 8,171 and 8,200

# Roll jumps: Investing.com splices contracts without adjusting, so the price jumps on
# roll days. Only the bond futures show this clearly and every quarter, so only they
# are fixed. (A broad "big jump" filter also deleted real events, e.g. the Sept 2019
# Saudi oil attack and the July 2025 copper crash, so it is not used.)
ROLL_WINDOWS = {"bund": (1, 10), "ty": (15, 31)}   # days of Mar/Jun/Sep/Dec
ROLL_SIZE = 3.0                                    # opening gap > 3x recent daily volatility


def read_investing(path: Path) -> pd.DataFrame:
    """Open and close, oldest first; weekend rows and today's unfinished row removed."""
    d = pd.read_csv(path, thousands=",")                       # "1,458.75" -> 1458.75
    d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")   # MONTH first
    d = d.set_index("Date").sort_index()[["Open", "Price"]].astype(float)
    if d.index.duplicated().any():
        raise ValueError(f"{path.name}: duplicate dates")
    d = d[(d.index < TODAY) & (d.index.dayofweek < 5)]        # Sunday-evening sessions are partial
    return d.rename(columns={"Open": "open", "Price": "close"})


def fix_bad_prints(d: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    d = d.copy()
    for day in pd.to_datetime(dates):
        d.loc[day, ["open", "close"]] = np.nan
    return d.interpolate(limit=1)                              # one bad day -> neighbours' average


def roll_days(d: pd.DataFrame, first: int, last: int) -> pd.Series:
    """Quarterly roll days: a big opening gap, in the roll window, with little move after the open."""
    r = np.log(d["close"]).diff()
    vol = r.rolling(60).std().shift(1)                         # recent volatility, known beforehand
    gap = np.log(d["open"] / d["close"].shift())
    after_open = np.log(d["close"] / d["open"])
    window = d.index.month.isin([3, 6, 9, 12]) & (d.index.day >= first) & (d.index.day <= last)
    return window & (gap.abs() > ROLL_SIZE * vol) & (after_open.abs() < 0.5 * gap.abs())


def market_returns(key: str) -> tuple[pd.Series, int]:
    d = read_investing(RAW / f"{key}.csv")
    if key in BAD_PRINTS:
        d = fix_bad_prints(d, BAD_PRINTS[key])
    r = np.log(d["close"]).diff()
    n_rolls = 0
    if key in ROLL_WINDOWS:
        rolls = roll_days(d, *ROLL_WINDOWS[key])
        # keep the genuine move after the open; drop the gap between contracts
        r[rolls] = np.log(d["close"] / d["open"])[rolls]
        n_rolls = int(rolls.sum())
    return r.iloc[1:].rename(key), n_rolls


def check(ret: pd.DataFrame) -> None:
    assert ret.index.is_monotonic_increasing and ret.index.is_unique
    assert ret.index[0] < pd.Timestamp("2008-01-10") and ret.index[-1] < TODAY
    assert (ret.index.dayofweek < 5).all(), "weekend rows left"
    for k in ret:
        first = ret[k].first_valid_index()
        assert first < pd.Timestamp("2008-01-10"), f"{k} starts late ({first.date()})"
        assert ret[k].abs().max() < 0.7, f"{k} has an impossible daily move"
    assert abs(np.expm1(ret.loc["2020-03-16", "es"]) + 0.104) < 0.01, "S&P futures 16 Mar 2020 should be about -10.4%"
    assert abs(ret.loc["2025-01-14":"2025-01-15", "spi"]).max() < 0.02, "SPI bad print not fixed"


def main() -> None:
    cols, rolls = [], {}
    for key in MARKETS:
        r, n = market_returns(key)
        cols.append(r)
        rolls[key] = n
    ret = pd.concat(cols, axis=1, sort=True)       # NaN where a market didn't trade that day
    ret.index.name = "date"
    check(ret)

    CLEAN.mkdir(exist_ok=True)
    ret.to_csv(CLEAN / "returns.csv")
    pd.DataFrame(MARKETS, index=["name", "asset_class"]).T.rename_axis("market").to_csv(CLEAN / "markets.csv")

    print(f"{len(ret)} days, {ret.index[0].date()} to {ret.index[-1].date()}, {ret.shape[1]} markets")
    print(f"Roll jumps removed: {', '.join(f'{k} {n}' for k, n in rolls.items() if n)}")
    print(f"Bad prints fixed: {sum(len(v) for v in BAD_PRINTS.values())}")
    summary = pd.DataFrame({"days": ret.count(),
                            "annual vol %": ret.std() * np.sqrt(252) * 100,
                            "worst day %": np.expm1(ret.min()) * 100,
                            "best day %": np.expm1(ret.max()) * 100}).round(1)
    print(summary.to_string())
    print("All checks passed.")


if __name__ == "__main__":
    main()
