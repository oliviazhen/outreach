"""Checks on the results.   python -m pytest tests -q   (run from the project folder)"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from review import Report, figures, sums  # noqa: E402

R = json.load(open("outputs/model.json"))
ALL, T = pd.read_csv("outputs/checks.csv"), pd.read_csv("outputs/locked.csv")


def test_marks_match_the_source():
    x = [json.loads(l) for l in open("data_raw/results/gpt-4_oracle.jsonl")]
    assert ALL[ALL["run"] == "gpt-4_oracle"]["wrong"].sum() == sum(i["label"] == "Incorrect Answer" for i in x)


def test_locked_questions_stay_apart():
    assert not set(ALL[~ALL["locked"]]["id"]) & set(T["id"]) and T["id"].nunique() == 50 and len(T) == R["tested"]


def test_share_found_recalculated():
    n = round(0.3 * len(T))
    assert abs(T.sort_values("risk", ascending=False, kind="stable").head(n)["wrong"].sum() / T["wrong"].sum() - R["found"][5]) < 0.001


def test_shuffled_risk_finds_nothing():
    rng, n = np.random.default_rng(0), round(0.3 * len(T))
    f = np.array([T["wrong"].to_numpy()[rng.permutation(len(T))[:n]].sum() / T["wrong"].sum() for _ in range(1000)])
    assert abs(f.mean() - 0.3) < 0.01 and np.mean(f >= R["found"][5]) < 0.01


def test_sums_and_figures():
    s = sums("DPO = 365 * 1,380.5 / 7,890 = 43.94")
    assert len(s) == 1 and not s[0]["ok"] and s[0]["should"] == 63.86
    assert sums("(1,587 + 1,174) / 2 = 1,380.5")[0]["ok"]
    r = Report("Contents\fCost of sales 7,772\fNotes")
    assert r.find(7772, 1) == 2 and r.find(9999, 1) is None and r.find(7.772, 1e9) == 2


def test_browser_gives_the_same_checks():
    rows = []
    for f in ("gpt-4_oracle", "claude-2_inContext_reverse"):
        for l in open(f"data_raw/results/{f}.jsonl"):
            a = str(json.loads(l)["model_answer"])
            rows.append({"a": a, "s": [[z["sum"], z["said"], z["ok"]] for z in sums(a)], "f": [x[0] for x in figures(a)]})
    assert subprocess.run(["node", "tests/same_as_python.js"], input=json.dumps(rows), text=True).returncode == 0
