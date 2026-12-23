"""
Step 2: turn every yield into a price, so trades can be valued in dollars, coupons included.

Input  (data_clean/): yields.csv, bonds.csv
Output (data_clean/): price.csv   dirty price per $100 face value
                      dv01.csv    price change for a 0.01% move in yield
                      value.csv   dirty price plus every coupon paid so far (what a holder has)

Run from the project folder:  python 2_pricing.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

import bond_tools as bt

CLEAN = Path("data_clean")


def main() -> None:
    y = pd.read_csv(CLEAN / "yields.csv", index_col="date", parse_dates=True)
    bonds = pd.read_csv(CLEAN / "bonds.csv", index_col="bond", parse_dates=["maturity"])
    P, D, V = (pd.DataFrame(np.nan, index=y.index, columns=y.columns) for _ in range(3))

    for b in y:
        s = y[b].dropna()
        c, m = bonds.loc[b, "coupon"], bonds.loc[b, "maturity"]
        dates = bt.coupon_dates(m, y.index[0])
        p, d, v = [], [], []
        for day, yld in s.items():
            if day >= m:
                p.append(np.nan); d.append(np.nan); v.append(np.nan)
                continue
            tau, pay = bt.cashflows(c, m, day)
            p.append(bt.price(yld, tau, pay))
            d.append(bt.dv01(yld, tau, pay))
            v.append(p[-1] + c / 2 * sum(x <= day for x in dates[1:]))
        P.loc[s.index, b], D.loc[s.index, b], V.loc[s.index, b] = p, d, v

    # A bond whose yield equals its coupon is worth $100 on a coupon date
    tau, pay = bt.cashflows(5.0, pd.Timestamp("2036-06-21"), pd.Timestamp("2026-06-21"))
    assert abs(bt.price(5.0, tau, pay) - 100) < 1e-9
    assert (P.stack().dropna() > 0).all() and (D.stack().dropna() > 0).all()

    P.to_csv(CLEAN / "price.csv", float_format="%.6f")
    D.to_csv(CLEAN / "dv01.csv", float_format="%.8f")
    V.to_csv(CLEAN / "value.csv", float_format="%.6f")
    print(f"Priced {int(P.notna().sum().sum()):,} bond-days, {P.min().min():.1f} to {P.max().max():.1f} per $100")
    print("All checks passed.")


if __name__ == "__main__":
    main()
