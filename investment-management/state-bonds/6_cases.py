"""
Step 6: the examples on the page. Four real trades, one for each lesson, and every bond on the latest day.

The four trades are chosen as illustrations, after seeing the results. They are not evidence:
the averages in step 5 are.

Output (outputs/): cases.json   clues, daily profit and result of each example
                   today.json   the four gaps and three checks for every bond on the latest day
Run from the project folder:  python 6_cases.py
"""

import json

import numpy as np
import pandas as pd

import trust as T

CASES = [("2022-03-31", "VIC 3202"), ("2022-01-31", "QLD 4077"), ("2021-10-29", "NT 2770"), ("2019-06-28", None)]


def main() -> None:
    read = lambda f: pd.read_csv(T.CLEAN / f, index_col="date", parse_dates=True)
    B = pd.read_csv(T.CLEAN / "bonds.csv", index_col="bond", parse_dates=["maturity"])
    P, D, V, Y = read("price.csv"), read("dv01.csv"), read("value.csv"), read("yields.csv")
    gaps = {m: read(f"gap_{m}.csv") for m in T.MODELS}
    avg, t, cost = T.average_gap(), T.load(), T.R["cost_bp"]["medium"]
    name = lambda b: f"{B.loc[b, 'state']} {B.loc[b, 'coupon']:.2f}% {B.loc[b, 'maturity']:%B %Y}"
    cases = []
    for day, b in CASES:
        day = pd.Timestamp(day)
        x = t[(t["date"] == day) & t["signal"]]
        if b is None:                                        # the signal closest to that month's typical, small gain
            x = x[x["real"] & (x["gross"] > 0)]
            b = x.loc[(x["gross"] - x["gross"].median()).abs().idxmin(), "bond"]
        r = x[x["bond"] == b].iloc[0]
        go = P.index.get_loc(day) + 1
        trio, w = [r["shorter"], b, r["longer"]], np.array([-r["w_short"], 1.0, -r["w_long"]])
        held = V.iloc[go:go + T.H + 1][trio].interpolate()   # a day without a quote is drawn as a straight line
        path = [round(float(v), 2) for v in r["side"] * (held - held.iloc[0]).to_numpy() @ w / D.iloc[go][b]]
        assert abs(path[-1] - r["gross"]) < 0.02, "the daily path must end at the recorded profit"
        hist = avg[b].loc[:day].iloc[-T.R["stuck_days"]:].dropna()
        cases.append({"bond": name(b), "date": f"{day.day} {day:%B %Y}", "side": int(r["side"]), "gaps": {m: round(float(r[m]), 1) for m in T.MODELS},
                      "expected": round(float(r["expected"]), 1), "cost": cost, "same_way": round(100 * r["same_way"]),
                      "history": [round(float(v), 2) for v in hist.iloc[::2]], "real": bool(r["real"]), "worth": bool(r["worth"]), "working": bool(r["working"]),
                      "gross": round(float(r["gross"]), 1), "net": round(float(r["gross"]) - cost, 1), "path": path})
    last, share, rows = P.index[-1], t["closing"].dropna().iloc[-1], []
    for b in gaps["near"].loc[last].dropna().index:
        g = {m: float(gaps[m].loc[last, b]) for m in T.MODELS}
        side, a, sw = np.sign(g["sv"]), float(np.mean(list(g.values()))), T.same_way_share(avg, b, last)
        rows.append({"bond": name(b), "state": B.loc[b, "state"], "years": round((B.loc[b, "maturity"] - last).days / 365.25, 1), "yield": round(float(Y.loc[last, b]), 2),
                     "gaps": {m: round(v, 1) for m, v in g.items()}, "side": int(side), "signal": bool(abs(g["sv"]) >= T.R["signal_bp"]),
                     "real": bool(all(np.sign(v) == side for v in g.values())), "expected": round(float(share * side * a), 1), "worth": bool(share * side * a > cost),
                     "same_way": round(100 * sw), "working": bool(sw < T.R["stuck_share"])})
    (T.OUT / "cases.json").write_text(json.dumps(cases, indent=1, allow_nan=False))
    (T.OUT / "today.json").write_text(json.dumps({"date": f"{last.day} {last:%B %Y}", "bonds": rows}, indent=1, allow_nan=False))
    for c in cases:
        print(c["date"], c["bond"], c["gaps"], "checks", c["real"], c["worth"], c["working"], "gross", c["gross"], "net", c["net"])
    print(f"{last:%d %b %Y}: {sum(r['signal'] for r in rows)} signals among {len(rows)} bonds; models agree on {sum(r['signal'] and r['real'] for r in rows)}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
