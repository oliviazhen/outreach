"""
Step 4: turn each gap into a trade someone could actually do, and measure what it earned.

On the last trading day of each month, take each bond and hedge it with the same
state's bond just shorter and just longer. The two hedge weights are chosen so the trade
    - costs nothing to hold (money in = money out), and
    - doesn't care if all yields rise or fall together.
The trade starts the NEXT trading day, so a stale or mistyped price can't create a fake profit,
and is valued with real prices, coupons included. Profit is in bp of the bond's own yield.

Input  (data_clean/): gap_*.csv, price.csv, dv01.csv, value.csv, bonds.csv
Output (data_clean/): trades.csv   one row per bond per month: its state, the four gaps, and the profit of
                                   BUYING the bond over 5, 21, 63 and 126 trading days
                                   (same_day_* starts a day earlier, only used to test for stale prices)

Run from the project folder:  python 4_trades.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
MODELS = ["ns", "sv", "spline", "near"]
HOLD = [5, 21, 63, 126]
MIN_YEARS, MAX_SPAN = 1.0, 6.0        # hedge bonds must be within 6 years of each other


def hedge(p: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Weights on the shorter and longer bond (order: shorter, this bond, longer)."""
    return np.linalg.solve([[p[0], p[2]], [d[0], d[2]]], [p[1], d[1]])


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    last = index.to_series().groupby(index.to_period("M")).max()
    return pd.DatetimeIndex(last[last < index[-1]])


def main() -> None:
    read = lambda f: pd.read_csv(CLEAN / f, index_col="date", parse_dates=True)
    P, D, V = read("price.csv"), read("dv01.csv"), read("value.csv")
    gaps = {m: read(f"gap_{m}.csv") for m in MODELS}
    B = pd.read_csv(CLEAN / "bonds.csv", index_col="bond", parse_dates=["maturity"])
    days, rows = P.index, []

    for day in month_ends(days):
        T = (B["maturity"] - day).dt.days / 365.25
        g = pd.DataFrame({m: gaps[m].loc[day] for m in MODELS})
        k = days.get_loc(day)
        if k + 1 >= len(days):
            continue
        go = k + 1
        live = B.index[(T >= MIN_YEARS) & P.loc[day, B.index].notna()]
        trios = [x for _, g1 in B.loc[live].groupby("state") for x in zip(g1.index, g1.index[1:], g1.index[2:])]
        for s, b, l in trios:
            if T[l] - T[s] > MAX_SPAN or g.loc[b].isna().any():
                continue
            trio = [s, b, l]
            p0, d0, v0 = (X.iloc[go][trio].to_numpy(float) for X in (P, D, V))
            if not np.isfinite(p0).all():
                continue
            w = hedge(p0, d0)
            if (w < 0).any() or (w > 1.5).any():
                continue
            row = {"date": day, "bond": b, "state": B.loc[b, "state"], "shorter": s, "longer": l, "years": round(T[b], 3),
                   "span": round(T[l] - T[s], 3), "w_short": w[0], "w_long": w[1],
                   "size": (d0[1] + w @ d0[[0, 2]]) / d0[1], **g.loc[b].to_dict()}
            # the same trade started on the signal day itself, to show how much stale prices flatter it
            v_same, d_same = V.iloc[k][trio].to_numpy(float), D.iloc[k][trio].to_numpy(float)
            w_same = hedge(P.iloc[k][trio].to_numpy(float), d_same)
            for h in HOLD:
                end = V.iloc[k + h][trio].to_numpy(float) if k + h < len(days) else np.full(3, np.nan)
                row[f"same_day_{h}"] = ((end - v_same)[1] - w_same @ (end - v_same)[[0, 2]]) / d_same[1]
                v1 = V.iloc[go + h][trio].to_numpy(float) if go + h < len(days) else np.full(3, np.nan)
                move = v1 - v0
                row[f"buy_{h}"] = (move[1] - w @ move[[0, 2]]) / d0[1]
            rows.append(row)

    t = pd.DataFrame(rows)
    assert abs(t["size"] - 2).max() < 1e-6, "hedge should exactly match the bond's risk"
    t.to_csv(CLEAN / "trades.csv", index=False, float_format="%.5f")
    print(f"{len(t):,} bond-months, {t['date'].min().date()} to {t['date'].max().date()}, "
          f"{t.groupby('date').size().median():.0f} bonds in a typical month")
    print("All checks passed.")


if __name__ == "__main__":
    main()
