"""
Tests for the bond project. Each builds a small example where the right answer is known,
so a failure points at one piece of logic.

Run from the project folder:  python -m pytest tests/checks.py -v      (after the pipeline)
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import bond_tools as bt
import trust


def step(file: str):
    spec = importlib.util.spec_from_file_location("s" + file[0], ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cleaning, curves, trades = step("1_cleaning.py"), step("3_curves.py"), step("4_trades.py")
DAY = pd.Timestamp("2026-06-21")


def bond(coupon, years, y, day=DAY):
    tau, pay = bt.cashflows(coupon, day + pd.DateOffset(years=years), day)
    return bt.price(y, tau, pay), bt.dv01(y, tau, pay)


# ---------- bond maths ----------

def test_bond_is_worth_100_when_yield_equals_coupon():
    assert bond(4.25, 10, 4.25)[0] == pytest.approx(100)


def test_price_matches_the_textbook_annuity_formula():
    y, n = 0.05 / 2, 20
    assert bond(3.0, 10, 5.0)[0] == pytest.approx(1.5 * (1 - (1 + y) ** -n) / y + 100 * (1 + y) ** -n)


def test_dv01_matches_a_real_one_basis_point_move():
    p, d = bond(3.0, 10, 5.0)
    assert bond(3.0, 10, 4.995)[0] - bond(3.0, 10, 5.005)[0] == pytest.approx(d, rel=1e-6)


def test_first_payment_is_part_of_a_half_year_away():
    tau, pay = bt.cashflows(6.0, pd.Timestamp("2027-04-21"), pd.Timestamp("2027-01-20"))
    assert len(tau) == 1 and tau[0] == pytest.approx(91 / 182) and pay[0] == 103


# ---------- cleaning ----------

def test_one_day_error_is_blanked_but_a_lasting_move_is_kept():
    idx = pd.bdate_range("2020-01-01", periods=6)
    y = pd.DataFrame({b: [5.0] * 6 for b in "abcde"}, index=idx)
    y.loc[idx[2], "a"] = 5.5                     # jumps and comes straight back: an error
    y.loc[idx[3]:, "b"] = 5.5                    # moves and stays: real
    out, n = cleaning.drop_spikes(y)
    assert n == 1 and np.isnan(out.loc[idx[2], "a"]) and out["b"].notna().all()


# ---------- curves ----------

def planted(bump_bond=None, bump=0.0):
    """Fifteen bonds priced exactly off a known curve, with one pushed off it by `bump` bp."""
    T = np.arange(1.5, 16.5)
    beta, lam = np.array([0.055, -0.02, 0.01]), 2.0
    flows = [bt.cashflows(4.0, DAY + pd.Timedelta(days=int(x * 365.25)), DAY) for x in T]
    t, pay = np.concatenate([f[0] for f in flows]) / 2, np.concatenate([f[1] for f in flows])
    start = np.concatenate([[0], np.cumsum([len(f[0]) for f in flows])[:-1]])
    p = np.add.reduceat(pay * np.exp(-t * (bt.ns_basis(t, lam) @ beta)), start)
    risk = np.array([p[i] * T[i] * 0.8e-4 for i in range(len(T))])
    if bump_bond is not None:
        p[bump_bond] -= bump * risk[bump_bond]   # a lower price = a higher yield = cheap
    return T, t, pay, start, p, risk, lam


def test_curve_is_recovered_exactly_when_there_is_no_mispricing():
    T, t, pay, start, p, risk, lam = planted()
    beta, gap = bt.fit(bt.ns_basis(t, lam), t, pay, start, p, risk, np.array([0.05, 0.0, 0.0]))
    assert beta == pytest.approx([0.055, -0.02, 0.01], abs=1e-6) and abs(gap).max() < 1e-4


@pytest.mark.parametrize("shape", ["ns", "sv", "spline"])
def test_a_planted_cheap_bond_is_found(shape):
    T, t, pay, start, p, risk, lam = planted(7, 10.0)
    B = {"ns": lambda x: bt.ns_basis(x, lam), "sv": lambda x: bt.sv_basis(x, lam, 6.0),
         "spline": lambda x: bt.spline_basis(x, np.array([0, 3, 6, 10, 16.0]))}[shape](t)
    _, gap = bt.fit(B, t, pay, start, p, risk, np.array([0.05] + [0.0] * (B.shape[1] - 1)))
    assert gap.argmax() == 7 and 5 < gap[7] < 11


def test_neighbours_model_leaves_the_bond_itself_out():
    T = np.arange(1.0, 13.0)
    y = 4 + 0.05 * T
    y[5] += 0.08
    gap = curves.neighbours_gap(T, y)
    assert gap[5] == pytest.approx(8.0, abs=1e-6) and np.isnan(gap[0]) and np.isnan(gap[-1])


# ---------- the trade ----------

def test_hedge_costs_nothing_and_ignores_a_parallel_move():
    y = [4.0, 4.1, 4.2]
    p, d = map(np.array, zip(*[bond(4.0, n, v) for n, v in zip((4, 5, 6), y)]))
    w = trades.hedge(p, d)
    assert w @ p[[0, 2]] == pytest.approx(p[1]) and w @ d[[0, 2]] == pytest.approx(d[1])
    q = np.array([bond(4.0, n, v + 0.10)[0] for n, v in zip((4, 5, 6), y)])    # every yield up 10bp
    assert abs(((q - p)[1] - w @ (q - p)[[0, 2]]) / d[1]) < 0.02


def test_buying_a_cheap_bond_earns_the_gap_when_it_closes():
    p, d = map(np.array, zip(*[bond(4.0, n, v) for n, v in zip((4, 5, 6), (4.0, 4.10, 4.1))]))
    w = trades.hedge(p, d)
    q = p.copy()
    q[1] = bond(4.0, 5, 4.05)[0]                                              # its yield falls 5bp
    assert ((q - p)[1] - w @ (q - p)[[0, 2]]) / d[1] == pytest.approx(5.0, abs=0.02)


# ---------- the checks ----------

def test_expected_gain_uses_only_finished_trades():
    """Changing recent profits must not change what was known earlier."""
    dates = pd.date_range("2000-01-31", periods=30, freq="ME")
    t = pd.DataFrame({"date": np.repeat(dates, 10), "avg": 3.0, "buy_63": 1.5})
    a = trust.closing_share(t)
    t.loc[t["date"] >= dates[20], "buy_63"] = 99.0
    b = trust.closing_share(t)
    assert a.dropna().iloc[0] == pytest.approx(0.5)
    assert np.allclose(a.iloc[:24].dropna(), b.iloc[:24].dropna()) and b.iloc[-1] > 1


def test_same_way_share():
    idx = pd.bdate_range("2020-01-01", periods=126)
    avg = pd.DataFrame({"x": np.r_[-np.ones(63), np.ones(63)], "y": np.ones(126)}, index=idx)
    assert trust.same_way_share(avg, "x", idx[-1]) == 0.5 and trust.same_way_share(avg, "y", idx[-1]) == 1.0


def test_t_statistic_matches_the_simple_formula_without_overlap():
    x = pd.Series(np.random.default_rng(0).normal(0.5, 1, 400))
    assert trust.nw_t(x, lags=0) == pytest.approx(x.mean() / (x.std(ddof=0) / 20), rel=1e-9)


def test_real_trades_match_a_from_scratch_recalculation():
    """Rebuild one published trade straight from raw yields, without using the pipeline's price files."""
    y = pd.read_csv("data_clean/yields.csv", index_col="date", parse_dates=True)
    B = pd.read_csv("data_clean/bonds.csv", index_col="bond", parse_dates=["maturity"])
    t = pd.read_csv("data_clean/trades.csv", parse_dates=["date"])
    r = t[(t["date"] == "2020-11-30") & (t["bond"] == "TB137")].iloc[0]
    go = y.index.get_loc(r["date"]) + 1
    a, b = y.index[go], y.index[go + 63]
    v0, v1, dv = [], [], []
    for k in (r["shorter"], r["bond"], r["longer"]):
        c, m = B.loc[k, "coupon"], B.loc[k, "maturity"]
        val = lambda day, yld: sum(cf / (1 + yld / 200) ** n for n, cf in zip(*bt.cashflows(c, m, day)))
        paid = sum(c / 2 for d in bt.coupon_dates(m, a)[1:] if a < d <= b)
        v0.append(val(a, y.loc[a, k])); v1.append(val(b, y.loc[b, k]) + paid)
        dv.append((val(a, y.loc[a, k] - 0.005) - val(a, y.loc[a, k] + 0.005)))
    w = np.linalg.solve([[v0[0], v0[2]], [dv[0], dv[2]]], [v0[1], dv[1]])
    move = np.array(v1) - v0
    assert (move[1] - w @ move[[0, 2]]) / dv[1] == pytest.approx(r["buy_63"], abs=0.001)
