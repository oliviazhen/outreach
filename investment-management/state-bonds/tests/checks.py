"""Checks on the maths and results. Run from the project folder after the pipeline:  python -m pytest tests/checks.py -q"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import bond_tools as bt
import trust as T

read = lambda f: pd.read_csv(T.CLEAN / f, index_col="date", parse_dates=True)


def test_rules_are_the_commonwealth_rules():
    first = json.loads(Path("../bond-mispricing/rules.json").read_text())
    same = ["signal_model", "signal_bp", "hold_days", "stuck_share", "stuck_days", "min_past_trades", "cost_bp"]
    assert all(first[k] == T.R[k] for k in same)


def test_par_bond_is_worth_100():
    tau, pay = bt.cashflows(4.0, pd.Timestamp("2036-03-20"), pd.Timestamp("2026-03-20"))
    assert abs(bt.price(4.0, tau, pay) - 100) < 1e-9


def test_trades_recalculated_from_yields():
    """Price three bonds from their yields with separate code, and rebuild the profit of 60 trades."""
    Y, B = read("yields.csv"), pd.read_csv(T.CLEAN / "bonds.csv", index_col="bond", parse_dates=["maturity"])
    t = pd.read_csv(T.CLEAN / "trades.csv", parse_dates=["date"]).dropna(subset=["buy_63"]).sample(60, random_state=3)

    def flows(b, day):
        c, m, k, out = B.loc[b, "coupon"], B.loc[b, "maturity"], 0, []
        while m - pd.DateOffset(months=6 * k) > day:
            out.append((m - pd.DateOffset(months=6 * k), c / 2 + (100 if k == 0 else 0)))
            k += 1
        prev = m - pd.DateOffset(months=6 * k)
        first = out[-1][0]
        frac = (first - day).days / (first - prev).days
        return [(frac + i, p) for i, (_, p) in enumerate(reversed(out))]

    def worth(b, day, bump=0.0):
        y = Y.loc[day, b] + bump
        return sum(p / (1 + y / 200) ** n for n, p in flows(b, day))

    def paid(b, a, z):
        c, m = B.loc[b, "coupon"], B.loc[b, "maturity"]
        return c / 2 * sum(a < m - pd.DateOffset(months=6 * k) <= z for k in range(80))

    for _, r in t.iterrows():
        i = Y.index.get_loc(r["date"]) + 1
        a, z = Y.index[i], Y.index[i + 63]
        trio = [r["shorter"], r["bond"], r["longer"]]
        p = [worth(b, a) for b in trio]
        d = [(worth(b, a, -.005) - worth(b, a, .005)) for b in trio]
        w = np.linalg.solve([[p[0], p[2]], [d[0], d[2]]], [p[1], d[1]])
        gain = [worth(b, z) + paid(b, a, z) - q for b, q in zip(trio, p)]
        assert abs((gain[1] - w @ [gain[0], gain[2]]) / d[1] - r["buy_63"]) < 0.01


def test_hedge_is_always_the_same_state():
    t = pd.read_csv(T.CLEAN / "trades.csv")
    assert all(t[c].str.split().str[0].eq(t["state"]).all() for c in ("bond", "shorter", "longer"))


def test_random_sides_earn_nothing():
    t = T.load()
    x = t[t["signal"] & (t["period"] == "test")].dropna(subset=["gross"])
    rng = np.random.default_rng(1)
    fake = [(rng.choice([-1, 1], len(x)) * x["buy_63"]).mean() for _ in range(300)]
    assert abs(np.mean(fake)) < 0.02 and x["gross"].mean() > np.max(fake)


def test_tables_add_up():
    c = pd.read_csv(T.OUT / "checks.csv").set_index(["check", "group"])
    n = c.loc[("all signals", "all"), "trades"]
    for k in ("real", "worth", "working"):
        a, b = c.loc[(k, "passed")], c.loc[(k, "failed")]
        assert a["trades"] + b["trades"] == n
        assert abs((a["trades"] * a["average bp"] + b["trades"] * b["average bp"]) / n - c.loc[("all signals", "all"), "average bp"]) < 0.002
