"""
Step 7: is it still working?  How fast do gaps close, has that changed, and do stuck gaps do worse?

Output (outputs/): fading_years.csv  average profit by year
                   fading_path.csv   share of a gap still open after 1 to 126 trading days
                   fading_stuck.csv  profit of stuck gaps against gaps that keep moving
Run from the project folder:  python 7_fading.py
"""

import numpy as np
import pandas as pd

import trust as T

PATH = [0, 1, 2, 3, 5, 7, 10, 15, 21, 31, 42, 52, 63, 84, 105, 126]


def main() -> None:
    t = T.load()
    s = t[t["signal"]].dropna(subset=["gross"])
    y = s.groupby(s["date"].dt.year)["gross"].agg(trades="size", average_bp="mean", total="sum")
    y["after medium cost"] = y["average_bp"] - T.R["cost_bp"]["medium"]
    y.round(3).rename_axis("year").to_csv(T.OUT / "fading_years.csv")

    gap = pd.read_csv(T.CLEAN / f"gap_{T.R['signal_model']}.csv", index_col="date", parse_dates=True)
    out = {}
    for p in ("design", "test"):
        x = s[s["period"] == p]
        path = np.full((len(x), len(PATH)), np.nan)
        for i, (b, d, side) in enumerate(zip(x["bond"], x["date"], x["side"])):
            k = gap.index.get_loc(d)
            for j, n in enumerate(PATH):
                if k + n < len(gap):
                    path[i, j] = side * gap[b].iat[k + n]
        full = np.isfinite(path).all(axis=1)                 # the same trades at every point
        out[p] = 100 * path[full].mean(axis=0) / path[full][:, 0].mean()
    f = pd.DataFrame(out, index=pd.Index(PATH, name="days"))
    f.round(2).to_csv(T.OUT / "fading_path.csv")
    half = {p: next((float(np.interp(50, [f[p].iloc[i], f[p].iloc[i - 1]], [PATH[i], PATH[i - 1]]))
                     for i in range(1, len(PATH)) if f[p].iloc[i] <= 50), np.nan) for p in f}

    rows = []
    for p in ("design", "test"):
        x = s[s["period"] == p]
        for name, k in (("still moving", x[x["working"]]), ("stuck", x[~x["working"]])):
            rows.append({"period": p, "group": name, "share %": 100 * len(k) / len(x), **T.summary(k)})
        d = x.pivot_table(index="date", columns="working", values="gross").dropna()
        rows.append({"period": p, "group": "moving minus stuck", "months": len(d),
                     "average bp": (d[True] - d[False]).mean(), "t": T.nw_t(d[True] - d[False])})
    k = pd.DataFrame(rows).round(3)
    k.to_csv(T.OUT / "fading_stuck.csv", index=False)
    pd.Series(half, name="days").rename_axis("period").round(1).to_csv(T.OUT / "fading_halflife.csv")
    print(y.round(2).T.to_string(), "\n\n", f.round(0).T.to_string(), "\n\nDays to half closed:", half, "\n\n", k.to_string(index=False))
    assert np.allclose(f.iloc[0], 100)
    print("All checks passed.")


if __name__ == "__main__":
    main()
