"""
Step 1: load Australian signal returns and arrange them as tables.

Each signal ranks every Australian share on one measure (for example, price to book value) and reports the return of
the best-ranked shares minus the worst-ranked.

Input  (data_raw/):   aus_daily.zip, aus_monthly.zip   Global Factor Data, Australia (see data_raw/README.md)
                      cluster_labels.csv               which of 13 groups each signal belongs to
Output (data_clean/): daily.csv.gz    one column per signal, daily return
                      monthly.csv     one column per group, average monthly return of its signals, in %
Run from the project folder:  python 1_cleaning.py
"""

import json
from pathlib import Path

import pandas as pd

RAW, CLEAN, OUT = Path("data_raw"), Path("data_clean"), Path("outputs")
R = json.loads(Path("rules.json").read_text())


def table(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=["name", "date", "ret", "n_stocks_min"], parse_dates=["date"])
    d = d[d["n_stocks_min"] >= R["min_stocks"]]              # fewer shares than this on either side is too noisy
    return d.pivot(index="date", columns="name", values="ret").sort_index()


def main() -> None:
    groups = pd.read_csv(RAW / "cluster_labels.csv", index_col="characteristic")["cluster"]
    d, m = table(RAW / "aus_daily.zip"), table(RAW / "aus_monthly.zip") * 100
    assert set(d.columns) == set(m.columns) <= set(groups.index)
    odd = int((d.abs() > 0.2).sum().sum())
    d = d.mask(d.abs() > 0.2)                                # a 20% day for a whole portfolio is a data error
    # the two files should tell the same story: compounding the days should give the months
    built = ((1 + d["ret_12_1"].loc["2000":]).resample("ME").prod() - 1) * 100
    same = built.corr(m["ret_12_1"].reindex(built.index))
    assert same > 0.9, f"daily and monthly files disagree ({same:.2f})"
    g = pd.DataFrame({k: m[[c for c in groups.index[groups == k] if c in m]].mean(axis=1) for k in sorted(groups.unique())})
    for p in (CLEAN, OUT):
        p.mkdir(exist_ok=True)
    d.round(6).to_csv(CLEAN / "daily.csv.gz")
    g.round(5).to_csv(CLEAN / "monthly.csv")
    (OUT / "cleaning.json").write_text(json.dumps({"signals": d.shape[1], "days": len(d), "months": len(g), "errors_blanked": odd, "daily_vs_monthly": round(float(same), 3)}))
    print(f"{d.shape[1]} signals in {g.shape[1]} groups, {d.index[0].date()} to {d.index[-1].date()}. Errors blanked: {odd}. Daily against monthly correlation: {same:.2f}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
