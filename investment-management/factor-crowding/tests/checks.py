"""Checks on the results, recalculated separately. Run from the project folder after the pipeline:  python -m pytest tests/checks.py -q"""

import json

import numpy as np
import pandas as pd

R = json.load(open("rules.json"))
p = pd.read_csv("outputs/panel.csv", parse_dates=["date"])
d = pd.read_csv("data_clean/daily.csv.gz", index_col="date", parse_dates=True)
m = pd.read_csv("data_clean/monthly.csv", index_col="date", parse_dates=True)
lab = pd.read_csv("data_raw/cluster_labels.csv", index_col="characteristic")["cluster"]


def test_co_movement_recalculated():
    for _, q in p[p["date"] >= "2000"].sample(25, random_state=2).iterrows():
        x = d.loc[:q["date"], [c for c in lab.index[lab == q["group"]] if c in d]].tail(126)
        x = x.loc[:, x.notna().mean() > 0.9]
        cols = list(x)
        pairs = [x[a].corr(x[b]) for i, a in enumerate(cols) for b in cols[i + 1:]]
        assert abs(np.mean(pairs) - q["co_movement"]) < 1e-3


def test_rank_uses_only_the_past():
    g = p[p["group"] == "Value"].reset_index(drop=True)
    for i in (60, 150, 300, 400):
        assert abs((g["co_movement"][:i + 1] <= g["co_movement"][i]).mean() - g["co_movement_rank"][i]) < 1e-3


def test_next_return_starts_after_the_signal():
    for _, q in p.dropna(subset=["next_6"]).sample(25, random_state=3).iterrows():
        x = m.loc[m.index > q["date"], q["group"]].iloc[:6]
        assert len(x) == 6 and abs(x.mean() - q["next_6"]) < 1e-3


def test_no_result_without_a_history():
    first = p[p["state"].notna() & (p["state"] != "")].groupby("group")["date"].min()
    start = p.groupby("group")["date"].min()
    assert ((first - start).dt.days > 30 * (R["min_history"] - 2)).all()


def test_made_up_crowding_would_be_found():
    """If tight months really were followed by losses of 0.5% a month, the test used here would say so."""
    import importlib, sys
    sys.path.insert(0, ".")
    res = importlib.import_module("3_results")
    q = p[p["date"].between(*R["late"]) & (p["state"] != "")].copy()
    q["next_6"] -= 0.5 * (q["state"] == "tight")
    x = res.tight_minus_rest(q, "next_6", q["state"] == "tight")
    assert res.nw_t(x, 5) < -2
