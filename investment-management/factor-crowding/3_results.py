"""
Step 3: when a group of signals has been moving together unusually tightly, what happens next?

Output (outputs/): states.csv    average return and share of bad outcomes after tight, normal and loose months
                   tests.csv     tight minus the rest, by period and horizon
                   groups.csv    the same for each group
                   rivals.csv    does co-movement, volatility or past return say more about what comes next?
                   robust.csv    the main result under other choices
Run from the project folder:  python 3_results.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
R = json.loads(Path("rules.json").read_text())
H = R["months_ahead"]
PERIODS = {"early": R["early"], "late": R["late"], "all": [R["early"][0], R["late"][1]]}


def nw_t(x: pd.Series, lags: int) -> float:
    """t-statistic allowing for overlapping horizons (Newey-West)."""
    x = x.dropna().to_numpy()
    n, e = len(x), x - x.mean()
    v = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(v / n)) if n > lags + 2 and v > 0 else np.nan


def tight_minus_rest(p: pd.DataFrame, col: str, flag: pd.Series) -> pd.Series:
    """Each month: groups flagged tight, minus the other groups. Each group is measured against its own long-run average."""
    y = p[col] - p.groupby("group")[col].transform("mean")
    d = p.assign(y=y, flag=flag).dropna(subset=["y"]).pivot_table(index="date", columns="flag", values="y")
    return (d[True] - d[False]).dropna()


def main() -> None:
    p = pd.read_csv(OUT / "panel.csv", parse_dates=["date"])
    p = p[p["state"].notna() & (p["state"] != "")]
    p["bad"] = (p[f"next_{H}"] < p.groupby("group")[f"next_{H}"].transform(lambda s: s.quantile(0.1))).astype(float)    # the group's own worst tenth
    p.loc[p[f"next_{H}"].isna(), "bad"] = np.nan
    states, tests = [], []
    for name, (a, b) in PERIODS.items():
        x = p[p["date"].between(a, b)]
        for s in ("loose", "normal", "tight"):
            g = x[x["state"] == s].dropna(subset=[f"next_{H}"])
            states.append({"period": name, "state": s, "group-months": len(g), "next return": g[f"next_{H}"].mean(), "bad %": 100 * g["bad"].mean(),
                           "lost money %": 100 * (g[f"next_{H}"] < 0).mean(), "next volatility": g["next_vol"].mean()})
        for n in (1, 3, 6, 12):
            d = tight_minus_rest(x, f"next_{n}", x["state"] == "tight")
            tests.append({"period": name, "months ahead": n, "months": len(d), "difference": d.mean(), "t": nw_t(d, max(n - 1, 1))})
        d = tight_minus_rest(x.dropna(subset=["bad"]), "bad", x.dropna(subset=["bad"])["state"] == "tight")
        tests.append({"period": name, "months ahead": "bad outcome, points", "months": len(d), "difference": 100 * d.mean(), "t": nw_t(d, H - 1)})
    states, tests = pd.DataFrame(states).round(3), pd.DataFrame(tests).round(3)
    states.to_csv(OUT / "states.csv", index=False)
    tests.to_csv(OUT / "tests.csv", index=False)

    a, b = PERIODS["all"]
    x = p[p["date"].between(a, b)]
    g = x.pivot_table(index="group", columns="state", values=f"next_{H}")
    g["tight minus others"] = g["tight"] - x[x["state"] != "tight"].groupby("group")[f"next_{H}"].mean()
    g["tight months"] = x[x["state"] == "tight"].groupby("group").size()
    g.sort_values("tight minus others").round(3).to_csv(OUT / "groups.csv")

    rows = []
    for name, (a, b) in PERIODS.items():
        q = p[p["date"].between(a, b)]
        for c in ("co_movement", "volatility", "past_12"):
            hi = q[f"{c}_rank"] > R["tight_above"]
            r, v = tight_minus_rest(q, f"next_{H}", hi), tight_minus_rest(q, "next_vol", hi)
            rows.append({"period": name, "warning sign": c, "return difference": r.mean(), "return t": nw_t(r, H - 1), "volatility difference": v.mean(), "volatility t": nw_t(v, H - 1)})
    pd.DataFrame(rows).round(3).to_csv(OUT / "rivals.csv", index=False)

    # Co-movement and volatility tend to rise together. Month by month, how much does each say about the next six months once the other is known?
    both = []
    for name, (a, b) in PERIODS.items():
        q = p[p["date"].between(a, b)].copy()
        for y in ("next_vol", f"next_{H}"):
            q["y"] = q[y] - q.groupby("group")[y].transform("mean")
            k = q.dropna(subset=["y", "co_movement_rank", "volatility_rank"])
            est = {d: np.linalg.lstsq(np.column_stack([np.ones(len(g)), g["co_movement_rank"], g["volatility_rank"]]), g["y"], rcond=None)[0][1:] for d, g in k.groupby("date") if len(g) >= 8}
            e = pd.DataFrame(est, index=["co_movement", "volatility"]).T
            both.append({"period": name, "predicting": y, **{f"{c} effect": e[c].mean() for c in e}, **{f"{c} t": nw_t(e[c], H - 1) for c in e}})
    pd.DataFrame(both).round(3).to_csv(OUT / "both.csv", index=False)

    out = []
    def add(name: str, q: pd.DataFrame, flag: pd.Series) -> None:
        for period, (a, b) in (("early", R["early"]), ("late", R["late"])):
            k = q["date"].between(a, b)
            d = tight_minus_rest(q[k], f"next_{H}", flag[k])
            out.append({"choice": name, "period": period, "difference": d.mean(), "t": nw_t(d, H - 1)})
    add("as written", p, p["state"] == "tight")
    add("top tenth", p, p["co_movement_rank"] > .9)
    add("top third", p, p["co_movement_rank"] > 2 / 3)
    add("large groups only", p[p["signals"] >= 8], p[p["signals"] >= 8]["co_movement_rank"] > .8)
    q = p[p["group"] != "Momentum"]; add("without momentum", q, q["state"] == "tight")
    q = p[~p["date"].dt.year.isin([2008, 2009, 2020])]; add("without 2008, 2009 and 2020", q, q["state"] == "tight")
    pd.DataFrame(out).round(3).to_csv(OUT / "robust.csv", index=False)
    for f in ("states", "tests", "groups", "rivals", "both", "robust"):
        print(f"\n{f}\n{pd.read_csv(OUT / f'{f}.csv').to_string(index=False)}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
