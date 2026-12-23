"""Checks on the results, recalculated separately. Run from the project folder after the pipeline:  python -m pytest tests/checks.py -q"""

import json

import numpy as np
import pandas as pd

R = json.load(open("rules.json"))
f = pd.read_csv("outputs/flags.csv", index_col="flag")
m = pd.read_csv("outputs/monthly.csv", index_col="date", parse_dates=True)
raw = pd.read_csv("data_raw/aus_monthly.zip", parse_dates=["date"])


def test_averages_recalculated():
    for k in R["flags"]:
        x = raw[(raw["name"] == k) & (raw["n_stocks_min"] >= 10)].set_index("date")["ret"].loc["2008":] * 100
        sign = -1 if k == "dsale_drec" else 1
        assert len(x) == 216 and abs(sign * x.mean() - f.loc[k, "late"]) < 1e-3


def test_every_flag_points_the_right_way():
    """Buying the healthy side: high values for the five measures where high is healthy, low values for the rest."""
    side = raw.groupby("name")["direction"].first()
    for k in R["flags"]:
        wanted = 1 if k in R["high_is_healthy"] else -1
        assert (side[k] == wanted) != (k == "dsale_drec")


def test_nothing_left_out():
    assert len(R["flags"]) == 16 and set(f.index) == set(m.columns) == set(R["flags"])


def test_combination_is_the_plain_average():
    t = pd.read_csv("outputs/together.csv", index_col="choice")
    x = m.loc["2008":].mean(axis=1)
    assert abs(t.loc["all sixteen together", "return for risk"] - x.mean() / x.std() * np.sqrt(12)) < 1e-3
    assert abs(x.mean() - f["late"].mean()) < 1e-3
    assert abs(t.loc["all sixteen together", "worst fall"] - min(x.iloc[i:j].sum() for i in range(0, 216) for j in range(i + 1, 217))) < 0.05


def test_chance_estimate_with_plain_noise():
    rng, hits = np.random.default_rng(5), []
    for _ in range(200):
        x = rng.normal(0, 2.5, (216, 16))
        hits.append(((x.mean(0) / x.std(0, ddof=1) * 216 ** .5) >= 2).sum())
    assert abs(np.mean(hits) - json.load(open("outputs/luck.json"))["by_luck_average"]) < 0.4
