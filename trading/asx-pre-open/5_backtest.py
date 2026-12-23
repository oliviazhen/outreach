"""
Step 5: how much of an option seller's losses would the flags have seen coming?

A trader sells at-the-money ASX 200 options each day at the ASX VIX and hedges
daily. Their daily P&L, in vol points:

    P&L = (VIX^2 / 252 - (100 * return)^2) / (2 * VIX) 

They earn the variance the VIX priced and pay the variance that happened, so
calm days are small gains and big moves (either way) are losses.

Three warning rules are compared:
    alert              the model's top 3% of mornings
    caution or alert   the model's top 10%
    VIX rule           US VIX up more than 14% overnight (a simple one-line baseline)

Input  : outputs/asx_magnitude.csv (step 4), data_clean/asx_overnight.csv (step 2)
Output : outputs/asx_backtest.csv          one row per rule
         outputs/asx_backtest_by_year.csv  share of losses caught, each year

        
Run from the project folder:  python 5_backtest.py

- Recall that we only profit if the ASX moved less than what the VIX moved -  We are betting on the market being calmer than what people fear (this is why there are a cumulation of smaller wins)
The profit has a ceiling (the full premium, kept on a day the ASX doesn't move), but the loss doesn't, since the ASX can move far more than the VIX priced. Because the payout grows with the square of the move, losses can be many times larger than the premium collected.


"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
ANNUAL = 252
SURPRISE_TOP = 0.05          # "surprise days": the 5% that moved furthest beyond the VIX
VIX_RULE = np.log(1.14)      # US VIX up more than 14% overnight (log change)


def load() -> pd.DataFrame:
    s = pd.read_csv(OUT / "asx_magnitude.csv", parse_dates=["date"], index_col="date")
    over = pd.read_csv(CLEAN / "asx_overnight.csv", parse_dates=["date"], index_col="date")
    return s.join(over[["dvix"]])


def option_pnl(iv: pd.Series, ret: pd.Series) -> pd.Series:
    """Daily P&L of a short, daily-hedged at-the-money option, in vol points."""
    return (iv ** 2 / ANNUAL - (100 * ret) ** 2) / (2 * iv)


def score(flagged: pd.Series, s: pd.DataFrame, losses: pd.Series, surprise: pd.Series) -> dict:
    share_days = float(flagged.mean())
    share_losses = float(losses[flagged].sum() / losses.sum())
    return {"days_flagged": int(flagged.sum()),
            "share_of_days": share_days,
            "share_of_losses": share_losses,
            "losses_per_day_vs_random": share_losses / share_days,
            "avg_move_x": float(s.loc[flagged, "actual_move_x"].mean()),
            "surprise_capture": float(flagged[surprise].mean()),
            "precision": float(surprise[flagged].mean())}


def main() -> None:
    s = load()
    pnl = option_pnl(s["iv"], s["ret"])
    losses = pnl.clip(upper=0)                                   # losing days only
    surprise = s["actual_move_x"] >= s["actual_move_x"].quantile(1 - SURPRISE_TOP)

    rules = {"Alert (top 3%)": s["flag"].eq("alert"),
             "Caution or alert (top 10%)": s["flag"].isin(["caution", "alert"]),
             "US VIX up >14% overnight": s["dvix"] >= VIX_RULE}

    # Checks
    one_day = np.sqrt(15 ** 2 / ANNUAL) / 100                    # a move exactly as priced
    assert abs(option_pnl(pd.Series([15.0]), pd.Series([one_day])).iloc[0]) < 1e-12, \
        "a day that moves exactly as the VIX priced should give zero P&L"
    assert s["flag"].isin(["normal", "caution", "alert"]).all(), "every day needs one flag"
    by_flag = losses.groupby(s["flag"]).sum()
    assert abs(by_flag.sum() - losses.sum()) < 1e-9, "losses by flag should add up to the total"

    table = pd.DataFrame({name: score(f, s, losses, surprise) for name, f in rules.items()}).T

    print(f"Test period: {s.index[0].date()} to {s.index[-1].date()} ({len(s)} days)")
    print(f"Seller's total P&L: {pnl.sum():+.0f} vol pts; losses {losses.sum():.0f}; "
          f"losing days {(pnl < 0).mean():.0%}")
    print(f"Average move on normal days: {s.loc[s['flag'].eq('normal'), 'actual_move_x'].mean():.2f}x the VIX\n")
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))

    # By year: share of each year's losses that fell on alert / caution-or-alert days
    year = s.index.year
    by_year = pd.DataFrame({
        "days": s.groupby(year).size(),
        "alert_share_of_losses": losses[rules["Alert (top 3%)"]].groupby(year[rules["Alert (top 3%)"]]).sum()
                                 / losses.groupby(year).sum(),
        "caution_or_alert_share_of_losses": losses[rules["Caution or alert (top 10%)"]]
                                 .groupby(year[rules["Caution or alert (top 10%)"]]).sum()
                                 / losses.groupby(year).sum(),
    }).fillna(0) + 0.0          # + 0.0 turns -0.00 into 0.00
    by_year["days"] = by_year["days"].astype(int)
    by_year.index.name = "year"
    print("\nShare of each year's losses on flagged days")
    print(by_year.to_string(float_format=lambda v: f"{v:.2f}"))

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "asx_backtest.csv")
    by_year.to_csv(OUT / "asx_backtest_by_year.csv")


if __name__ == "__main__":
    main()