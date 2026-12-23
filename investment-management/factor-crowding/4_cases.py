"""
Step 4: the four examples on the page, and where every group stands now. The examples are illustrations, chosen after seeing the results.

Output (outputs/): cases.json   each group's co-movement up to that month, and its return over the next six months
                   today.json   every group in the latest month
Run from the project folder:  python 4_cases.py
"""

import json

import pandas as pd

CASES = [("Value", "2007-11-30"), ("Momentum", "2012-12-31"), ("Momentum", "2021-08-31"), ("Value", "2021-12-31")]


def main() -> None:
    p = pd.read_csv("outputs/panel.csv", parse_dates=["date"]).set_index(["group", "date"])
    m = pd.read_csv("data_clean/monthly.csv", index_col="date", parse_dates=True)
    d = pd.read_csv("data_clean/daily.csv.gz", index_col="date", parse_dates=True)
    lab = pd.read_csv("data_raw/cluster_labels.csv", index_col="characteristic")["cluster"]
    out = []
    for g, day in CASES:
        day = pd.Timestamp(day)
        q, h = p.loc[(g, day)], p.loc[g].loc[:day]
        x = 100 * d[[c for c in lab.index[lab == g] if c in d]].mean(axis=1)
        path = x[x.index > day].loc[:day + pd.offsets.MonthEnd(6)].cumsum()
        assert abs(path.iloc[-1] - 6 * q["next_6"]) < 3, "daily path and monthly returns should agree closely"
        out.append({"group": g, "date": f"{day:%B %Y}", "state": q["state"], "co": round(float(q["co_movement"]), 2), "rank": round(100 * q["co_movement_rank"]), "vol": round(float(q["volatility"]), 1),
                    "vol_usual": round(float(h["volatility"].median()), 1), "vol_rank": round(100 * q["volatility_rank"]), "past": round(12 * float(q["past_12"]), 1),
                    "history": [round(float(v), 3) for v in h["co_movement"].iloc[-60:]], "usual": round(float(h["co_movement"].median()), 3), "next": round(float(path.iloc[-1]), 1), "path": [0.0] + [round(float(v), 2) for v in path]})
    last = p.index.get_level_values("date").max()
    now = [{"group": g, "co": round(float(q["co_movement"]), 2), "rank": round(100 * q["co_movement_rank"]), "vol_rank": round(100 * q["volatility_rank"]), "state": q["state"], "past": round(12 * float(q["past_12"]), 1),
            "signals": int(q["signals"]), "history": [round(float(v), 3) for v in p.loc[g]["co_movement"].iloc[-120:]]} for (g, dd), q in p.iterrows() if dd == last]
    json.dump(out, open("outputs/cases.json", "w"), indent=1)
    json.dump({"date": f"{last:%B %Y}", "groups": now}, open("outputs/today.json", "w"), indent=1)
    for c in out:
        print(c["group"], c["date"], c["state"], c["rank"], "next six months", c["next"])
    print({g["group"]: g["rank"] for g in now})
    print("All checks passed.")


if __name__ == "__main__":
    main()
