"""
Step 1: load the Reserve Bank's state bond file (one sheet per state) into one table of daily yields.

Input  (data_raw/):   f16-1-semis.xlsx  table F16.1, state and territory bonds, 2013 to now
                      f16.xlsx          table F16, Commonwealth bonds, used only to draw the spread
Output (data_clean/): yields.csv        one column per state bond, yield in % a year (blank = not quoted)
                      bonds.csv         each bond's state, coupon (%) and maturity date
       (outputs/):    spreads.csv       monthly: extra yield of each state over the Commonwealth, at five and ten years

Run from the project folder:  python 1_cleaning.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW, CLEAN, OUT = Path("data_raw"), Path("data_clean"), Path("outputs")
STATES = ["NSW", "VIC", "QLD", "WA", "SA", "TAS", "NT", "ACT"]
NAME = re.compile(r"(\S+)\s+([\d.]+)% (\d{2}-\w{3}-\d{4})$")
SPIKE = 0.15          # a one-day jump of 15bp+ against every other bond, reversed the next day


def read_sheet(path: Path, sheet: str, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_excel(path, sheet_name=sheet, header=None)
    first = next(i for i in range(3, 25) if isinstance(d.iloc[i, 0], pd.Timestamp) or hasattr(d.iloc[i, 0], "year"))
    cols, rows, ids = [], [], []
    for c in d.columns[1:]:
        text = str(d.loc[2, c]).strip()
        m = NAME.search(text)
        if m and "Index" not in text:
            cols.append(c)
            ids.append(f"{label} {m[1]}")
            rows.append((label, float(m[2]), pd.to_datetime(m[3], format="%d-%b-%Y")))
    y = d.loc[first:, cols].apply(pd.to_numeric, errors="coerce")
    y.columns, y.index = ids, pd.to_datetime(d.loc[first:, 0])
    info = pd.DataFrame(rows, columns=["state", "coupon", "maturity"], index=ids)
    y = y[y.index.notna()].T.groupby(level=0).first().T         # a bond listed twice is the same bond
    return y, info[~info.index.duplicated()]


def drop_spikes(y: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Blank single-day errors: one bond jumps against the rest and jumps straight back."""
    move = y.diff().sub(y.diff().median(axis=1), axis=0)
    back = move.shift(-1)
    bad = (move.abs() > SPIKE) & (back.abs() > SPIKE) & (np.sign(move) != np.sign(back))
    return y.mask(bad), int(bad.sum().sum())


def at_years(y: pd.Series, info: pd.DataFrame, day: pd.Timestamp, years: float) -> float:
    """Yield at an exact maturity, read off a straight line between the bonds either side."""
    s = y.dropna()
    t = ((info.loc[s.index, "maturity"] - day).dt.days / 365.25).sort_values()
    return float(np.interp(years, t, s[t.index])) if len(t) > 1 and t.iloc[0] <= years <= t.iloc[-1] else np.nan


def main() -> None:
    parts = [read_sheet(RAW / "f16-1-semis.xlsx", s, s) for s in STATES]
    info = pd.concat([p[1] for p in parts]).sort_values(["state", "maturity"])
    y = pd.concat([p[0] for p in parts], axis=1).sort_index().dropna(how="all")
    y = y[y.index.dayofweek < 5].reindex(columns=info.index)
    y, n_bad = drop_spikes(y)
    y = y.dropna(axis=1, how="all")
    info = info.loc[y.columns]
    y.index.name = "date"

    assert y.index.is_monotonic_increasing and y.index.is_unique
    assert y.stack().dropna().between(-0.5, 12).all(), "impossible yield"
    for b in y:
        assert y[b].last_valid_index() <= info.loc[b, "maturity"], f"{b} quoted after it matured"
    for d in (CLEAN, OUT):
        d.mkdir(exist_ok=True)
    y.to_csv(CLEAN / "yields.csv")
    info.rename_axis("bond").to_csv(CLEAN / "bonds.csv")

    cy, ci = read_sheet(RAW / "f16.xlsx", "Data", "CGS")
    rows = []
    for day in y.index.to_series().groupby(y.index.to_period("M")).max():
        if day not in cy.index:
            continue
        for years in (5, 10):
            base = at_years(cy.loc[day], ci, day, years)
            rows += [{"date": day, "years": years, "state": s,
                      "spread": 100 * (at_years(y.loc[day, info.index[info["state"] == s]], info, day, years) - base)} for s in STATES]
    sp = pd.DataFrame(rows).set_index(["years", "date", "state"])["spread"].unstack()[STATES].dropna(how="all").round(2)
    sp = sp.iloc[np.lexsort((pd.to_datetime(sp.index.get_level_values(1)), sp.index.get_level_values(0)))]
    sp.to_csv(OUT / "spreads.csv")
    assert sp.stack().dropna().between(-20, 200).all(), "impossible spread"
    n = y.notna().sum(axis=1)
    (OUT / "cleaning.json").write_text(json.dumps({"errors_blanked": n_bad, "bonds": y.shape[1], "days": len(y),
                                                   "by_state": info["state"].value_counts().to_dict()}))
    print(f"{len(y)} days, {y.index[0].date()} to {y.index[-1].date()}, {y.shape[1]} bonds, {n.median():.0f} quoted on a typical day")
    print(f"Single-day errors blanked: {n_bad}\n{sp.loc[10].tail(3).to_string()}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
