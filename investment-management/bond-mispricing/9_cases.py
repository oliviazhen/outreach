"""
Step 9: the examples on the page. Four real trades, one for each lesson, and every bond on the latest day.

The four trades are chosen as illustrations, after seeing the results. They are not evidence:
the averages in steps 5 to 8 are.

Output (outputs/): cases.json   clues, daily profit path and result of each example
                   today.json   the four gaps and three checks for every bond on the latest day
Run from the project folder:  python 9_cases.py
"""

import json

import numpy as np
import pandas as pd

import trust as T

CASES = [("2018-12-31", "TB155"), ("2020-11-30", "TB137"), ("2016-07-29", "TB141"), ("2018-12-31", "TB146")]


def name(B: pd.DataFrame, b: str) -> str:
    return f"{B.loc[b, 'coupon']:.2f}% {B.loc[b, 'maturity']:%B %Y}"


def neighbours(gaps, B, day) -> list:
    g = gaps[T.R["signal_model"]].loc[day].dropna()
    return [[round((B.loc[b, "maturity"] - day).days / 365.25, 2), round(v, 2), b] for b, v in g.items()]


def main() -> None:
    read = lambda f: pd.read_csv(T.CLEAN / f, index_col="date", parse_dates=True)
    B = pd.read_csv(T.CLEAN / "bonds.csv", index_col="bond", parse_dates=["maturity"])
    P, D, V = read("price.csv"), read("dv01.csv"), read("value.csv")
    gaps = {m: read(f"gap_{m}.csv") for m in T.MODELS}
    avg, t, cost = T.average_gap(), T.load(), T.R["cost_bp"]["medium"]

    cases = []
    for day, b in CASES:
        day = pd.Timestamp(day)
        r = t[(t["date"] == day) & (t["bond"] == b)].iloc[0]
        assert r["signal"], "every example must be a real signal"
        go = P.index.get_loc(day) + 1
        trio = [r["shorter"], b, r["longer"]]
        w = np.array([-r["w_short"], 1.0, -r["w_long"]])
        held = V.iloc[go:go + T.H + 1][trio].interpolate()   # a day without a quote is drawn as a straight line
        path = [round(float(x), 2) for x in r["side"] * (held - held.iloc[0]).to_numpy() @ w / D.iloc[go][b]]
        assert abs(path[-1] - r["gross"]) < 0.02, "the daily path must end at the recorded profit"
        hist = avg[b].loc[:day].iloc[-T.R["stuck_days"]:].dropna()
        cases.append({"bond": name(B, b), "id": b, "date": f"{day:%d %B %Y}", "years": round(r["years"], 1),
                      "side": int(r["side"]), "gaps": {m: round(float(r[m]), 1) for m in T.MODELS},
                      "expected": round(float(r["expected"]), 1), "cost": cost, "same_way": round(100 * r["same_way"]),
                      "history": [round(float(x), 2) for x in hist.iloc[::2]], "curve": neighbours(gaps, B, day),
                      "real": bool(r["real"]), "worth": bool(r["worth"]), "working": bool(r["working"]),
                      "gross": round(float(r["gross"]), 1), "net": round(float(r["gross"]) - cost, 1), "path": path,
                      "hedge": [name(B, r["shorter"]), name(B, r["longer"])]})

    last = P.index[-1]
    share = t["closing"].dropna().iloc[-1]                   # what finished trades have earned back, latest month
    rows = []
    for b in gaps["near"].loc[last].dropna().index:
        g = {m: float(gaps[m].loc[last, b]) for m in T.MODELS}
        side = np.sign(g[T.R["signal_model"]])
        a, sw = float(np.mean(list(g.values()))), T.same_way_share(avg, b, last)
        rows.append({"bond": name(B, b), "years": round((B.loc[b, "maturity"] - last).days / 365.25, 1),
                     "yield": round(float(pd.read_csv(T.CLEAN / "yields.csv", index_col="date", usecols=["date", b]).iloc[-1, 0]), 3),
                     "gaps": {m: round(v, 1) for m, v in g.items()}, "side": int(side),
                     "signal": bool(abs(g[T.R["signal_model"]]) >= T.R["signal_bp"]),
                     "real": bool(all(np.sign(v) == side for v in g.values())),
                     "expected": round(float(share * side * a), 1), "worth": bool(share * side * a > cost),
                     "same_way": round(100 * sw), "working": bool(sw < T.R["stuck_share"])})
    (T.OUT / "cases.json").write_text(json.dumps(cases, indent=1, allow_nan=False))
    (T.OUT / "today.json").write_text(json.dumps({"date": f"{last:%d %B %Y}", "closing": round(float(share), 2), "bonds": rows}, indent=1, allow_nan=False))
    for c in cases:
        print(c["date"], c["bond"], c["gaps"], "checks", c["real"], c["worth"], c["working"], "gross", c["gross"], "net", c["net"])
    print(f"\n{last:%d %b %Y}: {sum(r['signal'] for r in rows)} signals among {len(rows)} bonds")
    for r in rows:
        if r["signal"]:
            print("  ", r["bond"], r["gaps"], "checks", r["real"], r["worth"], r["working"])
    print("All checks passed.")


if __name__ == "__main__":
    main()
