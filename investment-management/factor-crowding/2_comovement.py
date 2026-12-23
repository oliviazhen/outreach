"""
Step 2: at the end of each month, measure how tightly each group's signals have been moving together.

If many investors hold the same positions, buying and selling them together should make related signals move as one.
That is the idea behind using co-movement as a sign of crowding (Lou and Polk, 2022).

Output (outputs/): panel.csv   one row per group per month: co-movement, its rank against the group's own past,
                               volatility, past return, and returns over the next 1, 3, 6 and 12 months
Run from the project folder:  python 2_comovement.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN, OUT = Path("data_clean"), Path("outputs")
R = json.loads(Path("rules.json").read_text())


def average_correlation(x: pd.DataFrame) -> float:
    c = x.corr(min_periods=R["days"] // 2).to_numpy()
    return float(np.nanmean(c[np.triu_indices(len(c), 1)]))


def main() -> None:
    groups = pd.read_csv("data_raw/cluster_labels.csv", index_col="characteristic")["cluster"]
    d = pd.read_csv(CLEAN / "daily.csv.gz", index_col="date", parse_dates=True)
    m = pd.read_csv(CLEAN / "monthly.csv", index_col="date", parse_dates=True)
    rows = []
    for g in m:
        x = d[[c for c in groups.index[groups == g] if c in d]]
        for day in m.index[m.index >= "1991-06-30"]:
            w = x.loc[:day].iloc[-R["days"]:]
            w = w.loc[:, w.notna().mean() > 0.9]             # signals with a nearly full history over the window
            if w.shape[1] >= 4:
                rows.append({"date": day, "group": g, "signals": w.shape[1], "co_movement": average_correlation(w),
                             "volatility": 100 * w.mean(axis=1).std() * np.sqrt(252)})
    p = pd.DataFrame(rows)
    for n in (1, 3, 6, 12):
        ahead = m.rolling(n).mean().shift(-n).stack().rename(f"next_{n}")            # average % a month
        p = p.join(ahead, on=["date", "group"])
    p = p.join(m.rolling(12).mean().stack().rename("past_12"), on=["date", "group"])
    p = p.join(m.rolling(6).std().shift(-6).stack().rename("next_vol"), on=["date", "group"])
    for c in ("co_movement", "volatility", "past_12"):                                # rank against the group's own past only
        p[f"{c}_rank"] = p.groupby("group")[c].transform(lambda s: s.expanding(R["min_history"]).rank(pct=True))
    p["state"] = np.select([p["co_movement_rank"] > R["tight_above"], p["co_movement_rank"] <= R["loose_below"]], ["tight", "loose"], "normal")
    p.loc[p["co_movement_rank"].isna(), "state"] = ""
    assert p["co_movement"].between(-1, 1).all()
    p.round({c: 5 for c in p.select_dtypes("number")}).to_csv(OUT / "panel.csv", index=False)
    print(p.groupby("group")[["signals", "co_movement", "volatility"]].mean().round(2).to_string())
    print("All checks passed.")


if __name__ == "__main__":
    main()
