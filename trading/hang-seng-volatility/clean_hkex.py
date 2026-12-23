"""Stage 3: clean the parsed HKEX tables into an option surface ready for modelling.

Usage
  python clean_hkex.py
      Reads data/clean/options.csv.gz and data/clean/futures.csv.gz and writes
      data/clean/surface.csv.gz (one row per usable option per day)
      data/clean/forwards.csv   (one row per contract month per day)

What it does, in order
  1. Expiry dates     HSI options expire on the business day before the last
                      business day of the month. Needs the HK holiday list below.
  2. Time to expiry   calendar days, trading days, and tau in years for pricing.
  3. Underlying       the futures settle for the same month. If a month has no
                      futures price, a forward is implied from put-call parity.
  4. Filters          drops expired or near-expiry series, dead series,
                      tiny prices and prices that break no-arbitrage bounds.
  5. Implied vol      recomputed with Black-76 and compared with HKEX's own figure.
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

CLEAN_DIR = Path("data/clean")

# Settings you might want to change
RATE = 0.03            # HKD interest rate for discounting. IV barely moves with it at these maturities
MIN_TRADING_DAYS = 2   # drop series with fewer trading days than this left to expiry
MIN_PRICE = 2.0        # drop options priced below this many index points
MAX_YEARS = 1.0        # drop maturities beyond this (long-dated series rarely trade)

# Hong Kong exchange holidays (weekdays only). Weekends are handled separately.
HK_HOLIDAYS = {date.fromisoformat(d) for d in [
    # 2025
    "2025-01-01", "2025-01-29", "2025-01-30", "2025-01-31", "2025-04-04", "2025-04-18",
    "2025-04-21", "2025-05-01", "2025-05-05", "2025-07-01", "2025-10-01", "2025-10-07",
    "2025-10-29", "2025-12-25", "2025-12-26",
    # 2026
    "2026-01-01", "2026-02-17", "2026-02-18", "2026-02-19", "2026-04-03", "2026-04-06",
    "2026-04-07", "2026-05-01", "2026-05-25", "2026-06-19", "2026-07-01", "2026-10-01",
    "2026-10-19", "2026-12-25", "2026-12-28",
    # 2027
    "2027-01-01", "2027-02-08", "2027-02-09", "2027-03-26", "2027-03-29", "2027-04-05",
    "2027-05-13", "2027-06-09", "2027-07-01", "2027-09-16", "2027-10-01", "2027-10-08",
    "2027-12-27",
]}


# ---------- 1. Calendar and expiry ----------

def is_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in HK_HOLIDAYS


def expiry_date(month_start: date) -> date:
    """Business day before the last business day of the month."""
    d = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    while not is_business_day(d):   # last business day
        d -= timedelta(days=1)
    d -= timedelta(days=1)
    while not is_business_day(d):   # the one before it
        d -= timedelta(days=1)
    return d


def trading_days_between(start: date, end: date) -> int:
    """Trading days after start up to and including end."""
    days = pd.bdate_range(start + timedelta(days=1), end)
    return int(sum(d.date() not in HK_HOLIDAYS for d in days))


def check_calendar(dates: pd.Series) -> None:
    """Compare the holiday list with the days you actually have reports for."""
    have = set(dates)
    first, last = min(have), max(have)
    expected = {d.date() for d in pd.bdate_range(first, last) if is_business_day(d.date())}
    missing = sorted(expected - have)
    extra = sorted(have - expected)
    if missing:
        print(f"  calendar: {len(missing)} business days with no report, e.g. {missing[:5]}")
    if extra:
        print(f"  calendar: reports on days marked as holidays {extra}. Fix HK_HOLIDAYS")


# ---------- 5. Black-76 ----------

def black76_price(F, K, tau, sigma, r, is_call):
    sd = sigma * np.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    call = np.exp(-r * tau) * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = np.exp(-r * tau) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return np.where(is_call, call, put)


def black76_iv(price, F, K, tau, r, is_call, lo=0.01, hi=3.0, steps=60):
    """Vectorised bisection. Price rises with vol, so halve the bracket each step."""
    lo = np.full_like(price, lo)
    hi = np.full_like(price, hi)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        too_high = black76_price(F, K, tau, mid, r, is_call) > price
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    iv = 0.5 * (lo + hi)
    return np.where((iv < 0.011) | (iv > 2.99), np.nan, iv)   # stuck at a bound means no solution


# ---------- 3. Forwards ----------

def parity_forwards(opt: pd.DataFrame) -> pd.DataFrame:
    """F = K + e^(rT)(C - P) at the strike where call and put prices are closest."""
    pairs = opt.pivot_table(index=["date", "contract_month", "strike"], columns="cp",
                            values="close").dropna().reset_index()
    pairs["gap"] = (pairs["C"] - pairs["P"]).abs()
    best = pairs.loc[pairs.groupby(["date", "contract_month"])["gap"].idxmin()]
    return best[["date", "contract_month", "strike", "C", "P"]]


def build_forwards(opt: pd.DataFrame, fut: pd.DataFrame) -> pd.DataFrame:
    fwd = fut[["date", "contract_month", "settle"]].rename(columns={"settle": "fwd_futures"})
    par = parity_forwards(opt)
    keys = opt[["date", "contract_month", "tau"]].drop_duplicates()
    par = par.merge(keys, on=["date", "contract_month"])
    par["fwd_parity"] = par["strike"] + np.exp(RATE * par["tau"]) * (par["C"] - par["P"])
    out = keys.merge(fwd, on=["date", "contract_month"], how="left") \
              .merge(par[["date", "contract_month", "fwd_parity"]], on=["date", "contract_month"], how="left")
    out["fwd"] = out["fwd_futures"].where(out["fwd_futures"] > 0, out["fwd_parity"])
    out["fwd_source"] = np.where(out["fwd_futures"] > 0, "futures", "parity")
    return out


# ---------- Main ----------

def clean(opt: pd.DataFrame, fut: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    for df in (opt, fut):
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["contract_month"] = pd.to_datetime(df["contract_month"]).dt.date

    # 1 and 2. Expiry and time to expiry
    months = pd.Series(opt["contract_month"].unique())
    expiries = dict(zip(months, months.map(expiry_date)))
    opt["expiry"] = opt["contract_month"].map(expiries)
    opt["dte"] = (pd.to_datetime(opt["expiry"]) - pd.to_datetime(opt["date"])).dt.days
    opt["tau"] = opt["dte"] / 365.0
    pairs = opt[["date", "expiry"]].drop_duplicates()
    pairs["tdte"] = [trading_days_between(d, e) if e > d else 0 for d, e in zip(pairs["date"], pairs["expiry"])]
    opt = opt.merge(pairs, on=["date", "expiry"])

    counts = {"parsed": len(opt)}
    def keep(mask, label):
        nonlocal opt
        opt = opt[mask].copy()
        counts[label] = len(opt)

    # 4. Filters, before the forward so parity uses live prices only
    keep(opt["tdte"] >= MIN_TRADING_DAYS, f"at least {MIN_TRADING_DAYS} trading days left")
    keep(opt["tau"] <= MAX_YEARS, f"maturity up to {MAX_YEARS:g} year")
    keep((opt["volume"] > 0) | (opt["open_interest"] > 0), "traded today or has open interest")
    keep(opt["close"] >= MIN_PRICE, f"price at least {MIN_PRICE:g} points")

    # 3. Underlying
    fwd = build_forwards(opt, fut)
    opt = opt.merge(fwd[["date", "contract_month", "fwd", "fwd_source"]], on=["date", "contract_month"])
    keep(opt["fwd"].notna(), "has a forward")

    # No-arbitrage bounds. Price must exceed discounted intrinsic and stay below the discounted forward or strike
    disc = np.exp(-RATE * opt["tau"])
    is_call = opt["cp"].eq("C").to_numpy()
    intrinsic = disc * np.where(is_call, (opt["fwd"] - opt["strike"]).clip(lower=0),
                                (opt["strike"] - opt["fwd"]).clip(lower=0))
    upper = disc * np.where(is_call, opt["fwd"], opt["strike"])
    keep((opt["close"] > intrinsic) & (opt["close"] < upper), "inside no-arbitrage bounds")

    # 5. Implied vol
    opt["log_moneyness"] = np.log(opt["strike"] / opt["fwd"])
    opt["otm"] = np.where(opt["cp"].eq("C"), opt["strike"] >= opt["fwd"], opt["strike"] <= opt["fwd"])
    opt["iv_hkex"] = opt["iv"] / 100
    opt["iv_b76"] = black76_iv(opt["close"].to_numpy(float), opt["fwd"].to_numpy(float),
                              opt["strike"].to_numpy(float), opt["tau"].to_numpy(float),
                              RATE, opt["cp"].eq("C").to_numpy())
    keep(opt["iv_b76"].notna(), "implied vol solved")

    print("Rows left after each step")
    for label, n in counts.items():
        print(f"  {n:>9,}  {label}")

    cols = ["date", "contract_month", "expiry", "dte", "tdte", "tau", "strike", "cp", "close",
            "volume", "open_interest", "fwd", "fwd_source", "log_moneyness", "otm", "iv_hkex", "iv_b76"]
    return opt[cols].sort_values(["date", "expiry", "cp", "strike"]).reset_index(drop=True), fwd


def main() -> None:
    opt = pd.read_csv(CLEAN_DIR / "options.csv.gz")
    fut = pd.read_csv(CLEAN_DIR / "futures.csv.gz")
    print(f"Loaded {len(opt):,} option rows and {len(fut):,} futures rows")
    check_calendar(pd.to_datetime(opt["date"]).dt.date)

    surface, fwd = clean(opt, fut)
    surface.to_csv(CLEAN_DIR / "surface.csv.gz", index=False)
    fwd.to_csv(CLEAN_DIR / "forwards.csv", index=False)

    gap = (surface["iv_b76"] - surface["iv_hkex"]).abs()
    near = surface[surface["otm"] & (surface["log_moneyness"].abs() < 0.05)]
    near_gap = (near["iv_b76"] - near["iv_hkex"]).abs()
    print(f"\nsurface: {len(surface):,} rows, {surface['date'].nunique()} days -> {CLEAN_DIR / 'surface.csv.gz'}")
    print(f"forwards from futures: {(fwd['fwd_source'] == 'futures').mean():.0%}")
    print(f"IV check vs HKEX, all rows      median gap {gap.median() * 100:.2f} vol pts")
    print(f"IV check vs HKEX, near the money median gap {near_gap.median() * 100:.2f} vol pts")


if __name__ == "__main__":
    main()
