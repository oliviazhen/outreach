"""
Step 3: every day and for each state, ask four different models what each bond's yield "should" be.
Every state has its own curves, because lenders charge each state a different rate.

    ns         Nelson-Siegel curve        (level, slope, one hump)
    sv         Svensson curve             (adds a second hump)
    spline     natural cubic spline       (smooth joined pieces)
    near       the bond's neighbours only (a small curve through the six nearest, leaving it out)

A gap is the market yield minus the model's yield, in basis points (bp, 0.01%):
positive = the bond looks cheap, negative = it looks expensive.

Input  (data_clean/): yields.csv, price.csv, dv01.csv, bonds.csv
Output (data_clean/): gap_ns.csv, gap_sv.csv, gap_spline.csv, gap_near.csv
       (outputs/):    curve_fit.csv   how closely each model fits, by year
                      curve_days.csv  how often each state has enough bonds

Run from the project folder:  python 3_curves.py
"""

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import bond_tools as bt

CLEAN, OUT = Path("data_clean"), Path("outputs")
MODELS = ["ns", "sv", "spline", "near"]
MIN_YEARS = 1.0                       # shorter bonds trade like cash, not like the curve
LAM = np.array([0.7, 1.0, 1.5, 2.0, 3.0, 4.5, 6.5, 9.0])
PAIRS = [(a, b) for a in (0.7, 1.2, 2.0, 3.0) for b in (3.0, 5.0, 8.0, 13.0) if b > 1.4 * a]
KNOTS = np.array([1.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0])
NEAR = 6

Y = pd.read_csv(CLEAN / "yields.csv", index_col="date", parse_dates=True)
P = pd.read_csv(CLEAN / "price.csv", index_col="date", parse_dates=True)
D = pd.read_csv(CLEAN / "dv01.csv", index_col="date", parse_dates=True)
B = pd.read_csv(CLEAN / "bonds.csv", index_col="bond", parse_dates=["maturity"])


def years_left(day: pd.Timestamp) -> pd.Series:
    return (B["maturity"] - day).dt.days / 365.25


def neighbours_gap(T: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit a small curve (quadratic) through the nearest bonds, leave this bond out, compare."""
    out = np.full(len(T), np.nan)
    for i in range(1, len(T) - 1):                     # needs a bond on each side
        others = np.delete(np.arange(len(T)), i)
        use = others[np.argsort(np.abs(T[others] - T[i]))[:NEAR]]
        use = np.union1d(use, [i - 1, i + 1])
        x = T[use] - T[i]
        w = 1 / (0.5 + np.abs(x))                      # nearer bonds count for more
        out[i] = (y[i] - np.polyfit(x, y[use], 2, w=w)[-1]) * 100
    return out


def one_day(job: tuple[str, pd.Timestamp]) -> dict:
    state, day = job
    T = years_left(day)
    ok = Y.columns[(Y.loc[day].notna() & P.loc[day].notna()).to_numpy() & (T >= MIN_YEARS).to_numpy() & (B["state"] == state).to_numpy()]
    if len(ok) < 8:
        return {}
    T = T[ok].to_numpy()
    y, p, d = (X.loc[day, ok].to_numpy(float) for X in (Y, P, D))
    flows = [bt.cashflows(B.loc[b, "coupon"], B.loc[b, "maturity"], day) for b in ok]
    t = np.concatenate([f[0] for f in flows]) / 2
    pay = np.concatenate([f[1] for f in flows])
    start = np.concatenate([[0], np.cumsum([len(f[0]) for f in flows])[:-1]])
    cont = 2 * np.log1p(y / 200)                        # yields as continuous rates: the starting guess

    def best(shapes) -> np.ndarray:
        top = None
        for f in shapes:
            guess = np.linalg.lstsq(f(T), cont, rcond=1e-4)[0]
            _, gap = bt.fit(f(t), t, pay, start, p, d, guess)
            if np.isfinite(gap).all() and (top is None or gap @ gap < top @ top):
                top = gap
        return top if top is not None else np.full(len(T), np.nan)

    inner = KNOTS[(KNOTS > T[0]) & (KNOTS < T[-1])]
    while len(inner) > 1 and len(inner) + 2 > len(T) // 2:  # never more shape than half the bonds support
        inner = inner[::2]
    knots = np.concatenate([[0.0], inner, [T[-1]]])
    return {"state": state, "day": day, "bonds": list(ok),
            "ns": best([lambda x, a=a: bt.ns_basis(x, a) for a in LAM]),
            "sv": best([lambda x, a=a, b=b: bt.sv_basis(x, a, b) for a, b in PAIRS]),
            "spline": best([lambda x: bt.spline_basis(x, knots)]),
            "near": neighbours_gap(T, y)}


def main() -> None:
    with Pool() as pool:
        days = [r for r in pool.imap(one_day, [(s, d) for s in B["state"].unique() for d in Y.index], chunksize=64) if r]
    gaps = {m: pd.DataFrame(np.nan, index=Y.index, columns=Y.columns) for m in MODELS}
    for m in MODELS:
        arr, col = gaps[m].to_numpy(copy=True), {b: i for i, b in enumerate(Y.columns)}
        row = {d: i for i, d in enumerate(Y.index)}
        for r in days:
            arr[row[r["day"]], [col[b] for b in r["bonds"]]] = r[m]
        gaps[m] = pd.DataFrame(arr, index=Y.index, columns=Y.columns)
        gaps[m].to_csv(CLEAN / f"gap_{m}.csv", float_format="%.4f")

    fit = pd.DataFrame({m: (gaps[m] ** 2).mean(axis=1).pow(0.5).groupby(Y.index.year).median() for m in MODELS})
    OUT.mkdir(exist_ok=True)
    fit.round(2).rename_axis("year").to_csv(OUT / "curve_fit.csv")
    used = pd.Series([r["state"] for r in days]).value_counts()
    (used / len(Y) * 100).round(1).rename_axis("state").rename("days_with_curves_%").to_csv(OUT / "curve_days.csv")
    print("Share of days with enough bonds (8) for a curve, by state:", (used / len(Y) * 100).round(0).to_dict())
    assert (fit[["ns", "sv", "spline"]].median() < 10).all(), "a curve fits badly"
    print(f"Fitted {len(days):,} state-days. Typical gap in bp, by model:")
    print(fit.median().round(2).to_string())
    print("All checks passed.")


if __name__ == "__main__":
    main()
