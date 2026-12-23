"""Checks on the results, recalculated separately. Run from the project folder after the pipeline:  python -m pytest tests/checks.py -q"""

import json

import numpy as np
import pandas as pd

R = json.load(open("rules.json"))
f = pd.read_csv("outputs/signals.csv", index_col="signal")
r = pd.read_parquet("data_raw/PredictorLSretWide.parquet").set_index("date")
r.index = pd.to_datetime(r.index)
doc = pd.read_csv("data_raw/SignalDoc.csv")
doc = doc[doc["Cat.Signal"] == "Predictor"].set_index("Acronym")


def test_returns_recalculated():
    for s in f.sample(40, random_state=1).index:
        q, x = doc.loc[s], r[s].dropna()
        before = x.loc[str(int(q["SampleStartYear"])):str(int(q["SampleEndYear"]))]
        after = x.loc[str(int(q["Year"]) + 1):]
        assert abs(before.mean() - f.loc[s, "original"]) < 1e-3 and abs(after.mean() - f.loc[s, "after"]) < 1e-3
        assert abs(before.mean() / (before.std() / len(before) ** .5) - f.loc[s, "original_t"]) < 1e-3


def test_periods_never_overlap():
    y = r.index.year
    for s in f.index:
        q = doc.loc[s]
        assert not ((y <= q["SampleEndYear"]) & (y > q["Year"])).any() or q["Year"] < q["SampleEndYear"]


def test_checks_follow_the_rules():
    assert (f["real"] == (f["original_t"] >= R["min_t"])).mean() > 0.99
    assert (f["worth"] == (f["original"] - f["cost"] > R["min_net_return"])).mean() > 0.99
    assert (f["working"] == (f["waiting"] >= R["keep_share"] * f["original"])).mean() > 0.99


def test_cost_formula():
    assert np.isclose(f.loc[f["rebalance_months"] == 1, "cost"], 0.40).all() and np.allclose(f.loc[f["rebalance_months"] == 12, "cost"], 0.40 / 12, atol=1e-4)


def test_scores_add_up():
    s = pd.read_csv("outputs/score.csv").set_index(["era", "checks passed"])
    main = f[f["after"] < 3]
    assert s.loc["all"].loc[["0", "1", "2", "3"], "signals"].sum() == len(main)
    assert abs(s.loc[("all", "3"), "after"] - main.loc[main["passed"] == 3, "after"].mean()) < 1e-3


def test_shuffled_checks_find_nothing():
    main, rng = f[f["after"] < 3], np.random.default_rng(0)
    real = main.loc[main["passed"] == 3, "after"].mean() - main.loc[main["passed"] < 3, "after"].mean()
    fake = []
    for _ in range(2000):
        k = rng.permutation(main["passed"].to_numpy()) == 3
        fake.append(main.loc[k, "after"].mean() - main.loc[~k, "after"].mean())
    assert abs(np.mean(fake)) < 0.01 and np.mean(np.array(fake) >= real) < 0.01
