"""One typical example of each problem for the page: from the test worlds, the one closest to the average.   python demo.py"""
import json

import numpy as np

import ask
import drift
import fraud

A, F, R = (json.load(open(f"outputs/{f}.json")) for f in ("ask", "fraud", "drift"))
w = [ask.world(s) for s in range(1000, 1100)]
gap = [np.abs(np.array(x["act"]) - A["act"]).mean() + 2 * np.abs(np.array(x["wrong"]) - A["wrong"]).mean() + 2 * abs(x["copy"] - A["copy"]) for x in w]
a = ask.world(1000 + int(np.argmin(gap)), keep=True)
best = None
for s in range(1000, 1400):
    y = drift.year(np.random.default_rng(s), True)
    c = drift.caught(y, R["limit"], R["quarter_limit"])
    run = drift.running(y["seen"])
    if None in c or not 10 <= y["week"] <= 24 or (np.delete(run, y["bank"], 0).max() >= R["limit"]) or run[y["bank"], : y["week"]].max() >= R["limit"]:
        continue
    d = abs(c[0] - R["weeks"][0]) + abs(c[1] - R["weeks"][1])
    if best is None or d < best[0]:
        best = (d, s, y, c, run)
_, s, y, c, run = best
seen = y["seen"][:, drift.START:]
f = [fraud.world(s) for s in range(1000, 1012)]
i = int(np.argmin([abs(x["alone"].mean() - F["alone"]["all"]) + abs(x["both"].mean() - F["both"]["all"]) for x in f]))
json.dump({"ask": {"cells": a["cells"], "copy": a["copy_cells"]}, "drift": {"score": (run / R["limit"]).round(3).tolist(), "average": (seen.sum(0) / 200).round(4).tolist(), "bank": y["bank"], "week": y["week"], "caught": c[0], "quarter": c[1], "jump": round(y["jump"], 3)},
           "fraud": {"alone": f[i]["alone"].round(2).tolist(), "both": f[i]["both"].round(2).tolist(), "seen": f[i]["seen"]}}, open("outputs/demo.json", "w"))
print([(x.count("o"), x.count("x"), x.count("p")) for x in a["cells"]], a["copy_cells"].count("x"), s, y["bank"], y["week"], c, y["jump"], f[i]["seen"], f[i]["alone"].round(2), f[i]["both"].round(2))
