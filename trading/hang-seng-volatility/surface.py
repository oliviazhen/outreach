"""Stage 4: daily 30-day implied variance and realised variance.

Usage
  python surface.py
      Reads data/clean/surface.csv.gz and data/clean/futures.csv.gz and writes
      data/clean/daily_vol.csv with one row per trading day.

Columns (all in annualised vol points, e.g. 18.4 means 18.4%)
  iv30     30-day implied vol, built the same way as VHSI
  rv_past  realised vol over the previous 21 trading days
  rv_fwd   realised vol over the next 21 trading days (what iv30 was predicting)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from clean_hkex import expiry_date

CLEAN_DIR = Path("data/clean")
RATE = 0.03            # same rate as stage 3
MIN_DAYS_NEAR = 7      # roll to the next expiry when the near one has fewer calendar days left
MIN_STRIKES = 5        # a smile with fewer strikes than this is too thin to trust
TARGET_DAYS = 30
WINDOW = 21            # trading days in roughly one month


def load_smiles() -> pd.DataFrame:
    """Read the cleaned surface. Calls and puts are both kept because the strike
    nearest the forward needs the average of the two."""
    cols = ["date", "expiry", "dte", "tau", "strike", "cp", "close", "fwd"]
    s = pd.read_csv(CLEAN_DIR / "surface.csv.gz", usecols=cols, parse_dates=["date", "expiry"])
    return s[s["dte"] >= MIN_DAYS_NEAR]


def smile_variance(g: pd.DataFrame) -> float:
    """
    VIX-style variance for one date and one expiry.
    Adds up today's prices of the puts below the index and the calls above it, weighted by strike gap and 1/K², to get the market's expected volatility
    """

    F, T = g["fwd"].iloc[0], g["tau"].iloc[0]
    strikes = np.sort(g["strike"].unique())
    below = strikes[strikes <= F]
    if len(below) == 0:
        return np.nan
    K0 = below.max()

    calls = g[(g["cp"] == "C") & (g["strike"] > K0)].set_index("strike")["close"] # calls pay forward minus strike - keep the options that would be worthless if the market did not move (volatility measure)
    puts = g[(g["cp"] == "P") & (g["strike"] < K0)].set_index("strike")["close"]

    at_k0 = g.loc[g["strike"] == K0, "close"].mean()     # dividing strike where there is both a call and a put so take the average of call and put at K0
    Q = pd.concat([puts, pd.Series({K0: at_k0}), calls]).sort_index() # ordered row from ascending order
    if len(Q) < MIN_STRIKES:
        return np.nan

    K = Q.index.to_numpy(float)
    dK = np.gradient(K)    # half the gap to the strikes either side, one-sided at the ends
    total = np.sum(dK / K**2 * np.exp(RATE * T) * Q.to_numpy(float))
    return 2 / T * total - (F / K0 - 1) ** 2 / T


# ---------- Step 3 ----------

def thirty_day(variances: pd.DataFrame) -> pd.DataFrame:
    """One 30-day implied vol per day, blended from the two nearest expiries.
    A fixed horizon makes days comparable and matches VHSI."""

    T30 = TARGET_DAYS / 365
    rows = []
    for day, g in variances.dropna(subset=["var"]).groupby("date"):
        g = g.sort_values("tau")

        # the two nearest expiries give the most accurate 30-day figure since they give us the least active stretching, prices are the most trustworthy
        if len(g) < 2:
            continue
        near, nxt = g.iloc[0], g.iloc[1]
        T1, T2 = near["tau"], nxt["tau"]
        w1 = (T2 - T30) / (T2 - T1)
        var30 = (T1 * near["var"] * w1 + T2 * nxt["var"] * (1 - w1)) / T30
        rows.append({"date": day,
                     "near_expiry": near["expiry"].date(), "next_expiry": nxt["expiry"].date(),
                     "iv_near": 100 * np.sqrt(near["var"]), "iv_next": 100 * np.sqrt(nxt["var"]),
                     "iv30": 100 * np.sqrt(var30)})


        # output is about 294 readings across your data, one row each in daily_vol.csv
    
    return pd.DataFrame(rows)


# ---------- Step 4 ----------

def realised(futures: pd.DataFrame) -> pd.DataFrame:

    # Tidy the futures data
    f = futures[futures["settle"] > 0].copy()
    f["date"] = pd.to_datetime(f["date"])
    f["contract_month"] = pd.to_datetime(f["contract_month"])
    f["expiry"] = pd.to_datetime(f["contract_month"].dt.date.map(expiry_date))
    f = f.sort_values(["contract_month", "date"])

    # each contract's return from its previous settle
    f["ret"] = np.log(f["settle"]).groupby(f["contract_month"]).diff()

    # front month = nearest contract still trading after today. On expiry day this is
    # already the next month, so the return never jumps between two different contracts
    live = f[f["expiry"] > f["date"]]
    front = live.loc[live.groupby("date")["expiry"].idxmin(), ["date", "contract_month"]]

    r = front.merge(f[["date", "contract_month", "ret"]], on=["date", "contract_month"]) \
             .sort_values("date").set_index("date")["ret"]

    sq = r**2
    out = pd.DataFrame({"ret": r})
    past = sq.rolling(WINDOW).sum()
    out["rv_past"] = 100 * np.sqrt(past * 252 / WINDOW)
    out["rv_fwd"] = 100 * np.sqrt(past.shift(-WINDOW) * 252 / WINDOW)   # the next 21 days



    return out.reset_index()


# ---------- Step 5 ----------

def main() -> None:
    smiles = load_smiles()
    print(f"Loaded {len(smiles):,} option rows across {smiles['date'].nunique()} days")

    variances = (smiles.groupby(["date", "expiry"])
                 .apply(lambda g: pd.Series({"tau": g["tau"].iloc[0], "var": smile_variance(g)}),
                        include_groups=False)
                 .reset_index())
    iv = thirty_day(variances)

    rv = realised(pd.read_csv(CLEAN_DIR / "futures.csv.gz"))
    daily = iv.merge(rv, on="date", how="left")
    out = CLEAN_DIR / "daily_vol.csv"
    daily.to_csv(out, index=False, float_format="%.4f")

    print(f"daily_vol: {len(daily)} days, {daily['date'].min().date()} to {daily['date'].max().date()} -> {out}")
    print(daily[["iv30", "rv_past", "rv_fwd"]].describe().round(2).to_string())
    both = daily.dropna(subset=["rv_fwd"])
    print(f"\niv30 above rv_fwd on {(both['iv30'] > both['rv_fwd']).mean():.0%} of {len(both)} days")
    print("\nLast 5 days")
    print(daily[["date", "iv_near", "iv_next", "iv30", "rv_past"]].tail()
          .to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()


# Overall - This script turns thousands of option prices into two simple daily numbers 
# 169,000 rows - every option at every strike and expiry for every day 
# iv30 is how much volatility the market expects over the next 30 days
# rv_fwd is how much volatility actually happened
# rv_past is how much volatility happened over the previous month

