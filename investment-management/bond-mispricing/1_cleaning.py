"""
Step 1: load the three Reserve Bank files and join them into one table of daily bond yields.

Input  (data_raw/):   f16hist.xls (1992-2008), f16hist-2009-2013.xls, f16.xlsx (2013 to now)
Output (data_clean/): yields.csv   one column per Treasury Bond, yield in % a year (blank = not quoted)
                      bonds.csv    each bond's coupon (%) and maturity date

Only ordinary (nominal) Treasury Bonds are kept. Indexed bonds pay inflation, so their
yields can't be compared on the same curve.

Run from the project folder:  python 1_cleaning.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data_raw")
CLEAN = Path("data_clean")
NAME = re.compile(r"^Treasury Bond (\d+) ([\d.]+)% (\d{2}-\w{3}-\d{4})$")
SPIKE = 0.15          # a one-day jump of 15bp+ against every other bond, reversed the next day


def read_old(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two historical files: issue ID, coupon and maturity sit in rows 4-6."""
    d = pd.read_excel(path, sheet_name=0, header=None)
    cols = [c for c in d.columns[1:] if str(d.loc[3, c]).startswith("TB")]
    info = pd.DataFrame({"coupon": [round(float(d.loc[4, c]) * 100, 4) for c in cols],
                         "maturity": [pd.Timestamp(d.loc[5, c]) for c in cols]},
                        index=[str(d.loc[3, c]) for c in cols])
    return _yields(d, cols, info.index), info


def read_new(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The current file: everything is in a description such as 'Treasury Bond 119 6.25% 15-Apr-2015'."""
    d = pd.read_excel(path, sheet_name="Data", header=None)
    cols, rows, ids = [], [], []
    for c in d.columns[1:]:
        m = NAME.match(str(d.loc[2, c]).strip())
        if m:
            cols.append(c)
            ids.append(f"TB{m[1]}")
            rows.append((float(m[2]), pd.to_datetime(m[3], format="%d-%b-%Y")))
    info = pd.DataFrame(rows, columns=["coupon", "maturity"], index=ids)
    return _yields(d, cols, info.index), info


def _yields(d: pd.DataFrame, cols: list, ids) -> pd.DataFrame:
    y = d.loc[11:, cols].apply(pd.to_numeric, errors="coerce")
    y.columns = list(ids)
    y.index = pd.to_datetime(d.loc[11:, 0])
    return y[y.index.notna()].dropna(how="all")


def drop_spikes(y: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Blank single-day errors: one bond jumps against the rest and jumps straight back."""
    move = y.diff().sub(y.diff().median(axis=1), axis=0)
    back = move.shift(-1)
    bad = (move.abs() > SPIKE) & (back.abs() > SPIKE) & (np.sign(move) != np.sign(back))
    return y.mask(bad), int(bad.sum().sum())


def check(y: pd.DataFrame, info: pd.DataFrame) -> None:
    assert y.index.is_monotonic_increasing and y.index.is_unique
    assert (y.index.dayofweek < 5).all(), "weekend rows"
    assert y.index[0] == pd.Timestamp("1992-07-01"), "history should start 1 July 1992"
    assert y.stack().dropna().between(-0.5, 12).all(), "impossible yield"
    for b in y:
        assert y[b].last_valid_index() <= info.loc[b, "maturity"], f"{b} quoted after it matured"


def main() -> None:
    parts = [read_old(RAW / "f16hist.xls"), read_old(RAW / "f16hist-2009-2013.xls"), read_new(RAW / "f16.xlsx")]
    info = pd.concat([p[1] for p in parts])
    # the same bond must be described the same way in every file it appears in
    clash = info.groupby(level=0).nunique().max(axis=1)
    for b in clash[clash > 1].index:
        print(f"Description differs between files: {b}\n{info.loc[b].to_string()}")
    info = info[~info.index.duplicated(keep="last")].sort_values("maturity")
    y = pd.concat([p[0] for p in parts]).groupby(level=0).first().sort_index()
    y = y[y.index.dayofweek < 5].reindex(columns=info.index)
    y, n_bad = drop_spikes(y)
    y.index.name = "date"
    check(y, info)

    CLEAN.mkdir(exist_ok=True)
    y.to_csv(CLEAN / "yields.csv")
    info.rename_axis("bond").to_csv(CLEAN / "bonds.csv")
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/cleaning.json").write_text(json.dumps({"errors_blanked": n_bad}))
    n = y.notna().sum(axis=1)
    print(f"{len(y)} days, {y.index[0].date()} to {y.index[-1].date()}, {y.shape[1]} bonds")
    print(f"Bonds quoted per day: {n.min()} to {n.max()} (median {n.median():.0f})")
    print(f"Single-day errors blanked: {n_bad}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
