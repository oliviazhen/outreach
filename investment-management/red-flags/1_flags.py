"""
Step 1: sixteen accounting warning signs, measured on every Australian listed company.

Each month, companies are ranked on one warning sign. The return is that of the companies without the sign (best third)
minus the companies showing it most strongly (worst third). Positive means the flag was worth heeding.

Input  (data_raw/): aus_monthly.zip   Global Factor Data, Australia (see data_raw/README.md)
Output (outputs/):  monthly.csv   the sixteen monthly returns, in %
                    flags.csv     each flag before and after 2008
                    longer_list.csv   the eight others first considered
Run from the project folder:  python 1_flags.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
R = json.loads(Path("rules.json").read_text())


def nw_t(x: pd.Series, lags: int = 3) -> float:
    """t-statistic allowing for neighbouring months to be related (Newey-West)."""
    x = x.dropna().to_numpy()
    n, e = len(x), x - x.mean()
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n)) if n > lags + 2 and v > 0 else np.nan


def main() -> None:
    d = pd.read_csv("data_raw/aus_monthly.zip", usecols=["name", "direction", "date", "ret", "n_stocks_min"], parse_dates=["date"])
    d = d[d["n_stocks_min"] >= R["min_stocks"]]
    extra = d[d["name"].isin(R["also_considered"])]          # the rest of the longer list, used only for a robustness check
    side = extra.groupby("name")["direction"].first()
    x = extra.pivot(index="date", columns="name", values="ret").loc[R["early"][0]:] * 100
    OUT.mkdir(exist_ok=True)
    (x * pd.Series({k: 1 if side[k] == v else -1 for k, v in R["also_considered"].items()})).round(4).to_csv(OUT / "longer_list.csv")
    d = d[d["name"].isin(R["flags"])]
    assert set(d["name"]) == set(R["flags"])
    m = (d.pivot(index="date", columns="name", values="ret")[list(R["flags"])] * 100).loc[R["early"][0]:]
    # The data already buys the side its authors expected to do better. For receivables that is the flagged side, so turn it round.
    side = d.groupby("name")["direction"].first()
    m = m * pd.Series({k: (1 if side[k] == (1 if k in R["high_is_healthy"] else -1) else -1) for k in m})
    OUT.mkdir(exist_ok=True)
    m.round(4).to_csv(OUT / "monthly.csv")
    rows = []
    for k, (family, name, what) in R["flags"].items():
        a, b = (m[k].loc[p[0]:p[1]].dropna() for p in (R["early"], R["late"]))
        rows.append({"flag": k, "family": family, "name": name, "measure": what, "early_months": len(a), "early": a.mean(), "early_t": nw_t(a), "late_months": len(b), "late": b.mean(), "late_t": nw_t(b),
                     "last_ten_years": m[k].loc["2016":].mean(), "good_months_%": 100 * (b > 0).mean(), "worst_12m": b.rolling(12).sum().min()})
    f = pd.DataFrame(rows).set_index("flag")
    f["worked_early"], f["worked_late"] = f["early_t"] >= R["min_t"], f["late_t"] >= R["min_t"]
    f.round(3).to_csv(OUT / "flags.csv")
    assert (f["late_months"] == 216).all(), "every flag should cover every month since 2008"
    print(f[["name", "early", "early_t", "late", "late_t", "last_ten_years", "worked_early", "worked_late"]].round(2).to_string())
    print("All checks passed.")


if __name__ == "__main__":
    main()
