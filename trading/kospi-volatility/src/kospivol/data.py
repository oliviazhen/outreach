"""Load and align KOSPI 200 prices with the VKOSPI implied-volatility index.

VKOSPI is a 30-calendar-day implied volatility of KOSPI 200 options (like the VIX).
We match it with the realised volatility of the next 21 trading days.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 21          # trading days in one VKOSPI month (30 calendar days)
ANNUAL = 252          # trading days per year (Korea has ~246; 252 is the usual convention)


def _read_investing_csv(path: Path) -> pd.DataFrame:
    """Read a saved Investing.com file: keep date and price, drop repeats, oldest first."""
    d = pd.read_csv(path)
    d["Date"] = pd.to_datetime(d["Date"], format="%Y-%m-%d")
    d["Price"] = pd.to_numeric(d["Price"].astype(str).str.replace(",", ""))
    return d[["Date", "Price"]].drop_duplicates("Date").sort_values("Date")


def load(raw_dir: Path) -> pd.DataFrame:
    """One row per day that has both series: index level, return, realised vols and VKOSPI.

    Realised volatility is computed on the full KOSPI 200 calendar first, so the few
    days with no VKOSPI print don't shorten any return window.
    """
    from .updown import add_updown   # imported here to avoid a circular import

    k = _read_investing_csv(raw_dir / "kospi200_2003_2026.csv").rename(columns={"Price": "close"})
    v = _read_investing_csv(raw_dir / "vkospi_2013_2026.csv").rename(columns={"Price": "iv"})
    k = k.set_index("Date")
    k["ret"] = np.log(k["close"]).diff()
    k = add_updown(add_realised(k.dropna(subset=["ret"])))
    return k.join(v.set_index("Date"), how="inner")


def add_realised(df: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Add past and future realised volatility, all annualised in vol points (like VKOSPI)."""
    out = df.copy()
    r2 = out["ret"] ** 2
    # future: returns on days t+1 .. t+h (what the option seller is exposed to).
    # rolling(h).sum() on day t+h covers t+1..t+h; shift(-h) files it under day t.
    fut = r2.rolling(h).sum().shift(-h)
    out["rv_fwd"] = 100 * np.sqrt(fut * ANNUAL / h)
    # past windows, known at the close of day t (HAR inputs).
    # The month is 22 days here, the usual HAR convention (the future window is 21).
    for name, w in [("rv_d", 1), ("rv_w", 5), ("rv_m", 22)]:
        out[name] = 100 * np.sqrt(r2.rolling(w).mean() * ANNUAL)
    # downside part of the past month (semivariance)
    neg = (out["ret"].clip(upper=0) ** 2).rolling(22).mean()
    out["rv_m_down"] = 100 * np.sqrt(neg * ANNUAL)
    return out
