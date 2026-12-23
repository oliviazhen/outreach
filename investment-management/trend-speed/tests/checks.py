"""
Tests for the trend-speed project. Each test builds a small made-up example
where the right answer is known, so a failure points at one piece of logic.

Covers steps 1-6 and 8. Step 7 only reads earlier outputs, and checks itself when it runs.

Run from the project folder:  python -m pytest tests/checks.py -v
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def step(file: str):
    spec = importlib.util.spec_from_file_location(file.split(".")[0][2:], ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cleaning = step("1_cleaning.py")
scaling = step("2_scaling.py")
signals = step("3_signals.py")
returns = step("4_returns.py")
attribution = step("5_attribution.py")
blend = step("6_blend.py")
warning = step("8_warning.py")


def _write(tmp_path, rows):
    f = tmp_path / "x.csv"
    f.write_text('"Date","Price","Open"\n' + "\n".join(f'"{d}","{p}","{o}"' for d, p, o in rows))
    return f


def test_dates_are_month_first_and_commas_handled(tmp_path):
    f = _write(tmp_path, [("03/04/2020", "1,458.75", "1,450.00"), ("03/03/2020", "1,400.00", "1,390.00")])
    d = cleaning.read_investing(f)
    assert list(d.index) == [pd.Timestamp("2020-03-03"), pd.Timestamp("2020-03-04")]
    assert d["close"].iloc[1] == 1458.75


def test_weekend_and_today_rows_dropped(tmp_path):
    today = cleaning.TODAY
    f = _write(tmp_path, [(f"{today:%m/%d/%Y}", "3", "3"),
                          ("12/20/2026", "2", "2"),          # a Sunday
                          ("12/18/2026", "1", "1")])         # a Friday
    d = cleaning.read_investing(f)
    assert list(d.index) == [pd.Timestamp("2026-12-18")]


def test_bad_print_replaced_by_neighbours():
    idx = pd.bdate_range("2025-01-13", periods=3)
    d = pd.DataFrame({"open": [100.0, 50.0, 102.0], "close": [100.0, 50.0, 102.0]}, index=idx)
    fixed = cleaning.fix_bad_prints(d, [idx[1].strftime("%Y-%m-%d")])
    assert fixed.loc[idx[1], "close"] == 101.0


def test_roll_jump_removed_but_move_after_open_kept():
    """A quarterly roll day: big gap at the open, little move after it."""
    idx = pd.bdate_range("2025-10-01", "2026-03-31")    # 60+ days before the roll, for the volatility estimate
    close = pd.Series(100.0, index=idx) * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.003, len(idx))))
    d = pd.DataFrame({"close": close, "open": close.shift().fillna(close.iloc[0])})
    day = pd.Timestamp("2026-03-04")
    d.loc[day:, ["open", "close"]] *= 0.98                    # contract switch: everything shifts down 2%
    d.loc[day, "close"] = d.loc[day, "open"] * 1.001          # genuine move after the open: +0.1%
    after = d.index > day
    d.loc[after, "open"] = d["close"].shift()[after]          # later days open where the last one closed
    rolls = cleaning.roll_days(d, 1, 10)
    assert rolls[day] and rolls.sum() == 1


def test_roll_filter_ignores_days_outside_the_window():
    idx = pd.bdate_range("2025-10-01", "2026-04-30")
    close = pd.Series(100.0, index=idx) * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.003, len(idx))))
    d = pd.DataFrame({"close": close, "open": close.shift().fillna(close.iloc[0])})
    d.loc["2026-04-14":, ["open", "close"]] *= 0.95           # a real gap in April: not a roll month
    assert not cleaning.roll_days(d, 1, 10).any()



# ---------- step 2: scaling ----------

def test_size_uses_only_past_returns():
    """Changing the last day's return must not change the last day's size."""
    idx = pd.bdate_range("2020-01-01", periods=200)
    ret = pd.DataFrame({"x": np.random.default_rng(2).normal(0, 0.01, 200)}, index=idx)
    size = scaling.position_size(scaling.forecast_vol(ret))
    ret.iloc[-1] = 0.5
    assert np.isclose(scaling.position_size(scaling.forecast_vol(ret)).iloc[-1, 0], size.iloc[-1, 0])


def test_size_hits_target_with_floor_and_cap():
    vol = pd.DataFrame({"x": [0.20, 0.05, 0.001]})
    size = scaling.position_size(vol)["x"].tolist()
    assert np.isclose(size[0], 0.5)                       # 10% / 20%
    assert np.isclose(size[1], 2.0)                       # 10% / 5%
    assert size[2] == scaling.SIZE_CAP                    # tiny vol: floored, then capped


def test_scaled_market_runs_near_target():
    idx = pd.bdate_range("2015-01-01", periods=2000)
    ret = pd.DataFrame({"x": np.random.default_rng(3).normal(0, 0.03, 2000)}, index=idx)   # ~48% a year
    size = scaling.position_size(scaling.forecast_vol(ret))
    realised = scaling.scaled_long(ret, size)["x"].std() * np.sqrt(252)
    assert 0.09 < realised < 0.11



# ---------- step 3: signals ----------

def _trend(n=600, drift=0.002, seed=4):
    idx = pd.bdate_range("2010-01-01", periods=n)
    r = np.random.default_rng(seed).normal(drift, 0.01, n)
    return pd.DataFrame({"x": r, "y": -r}, index=idx)        # y trends down as x trends up


def test_signals_follow_the_trend():
    sig = signals.build(_trend(drift=0.004))                 # a clear trend: 0.4% a day against 1% noise
    for speed, s in sig.items():
        late = s.iloc[-200:]
        need = 0.6 if speed == "very fast" else 0.8          # 2-day averages are noisy by design
        assert (late["x"] > 0).mean() > need and (late["y"] < 0).mean() > need, speed


def test_signals_use_only_past_prices():
    ret = _trend()
    a = signals.build(ret)
    ret.iloc[-30:] = -0.05                                   # a crash in the last 30 days
    b = signals.build(ret)
    for speed in signals.SPEEDS:
        assert np.allclose(a[speed].iloc[:-30].fillna(0), b[speed].iloc[:-30].fillna(0)), speed


def test_signals_capped_and_faster_trades_more():
    sig = signals.build(_trend(drift=0.0))
    assert all(s.abs().max().max() <= signals.CAP + 1e-9 for s in sig.values())
    t = [signals.turnover(sig[k]) for k in signals.SPEEDS]
    assert t == sorted(t, reverse=True)                      # very fast trades most, very slow least



# ---------- step 4: returns ----------

def test_equal_risk_per_asset_class():
    m = pd.DataFrame({"name": list("abcdefg"),
                      "asset_class": ["Eq", "Eq", "Eq", "Eq", "Bd", "Bd", "Cm"]}, index=list("abcdefg"))
    w = returns.class_weights(m)
    assert np.isclose(w.sum(), 1)
    assert np.allclose(w.groupby(m["asset_class"]).sum(), 1 / 3)     # each class gets a third


def test_positions_use_yesterdays_signal():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(5)
    ret = pd.DataFrame({"x": rng.normal(0, 0.01, 300)}, index=idx)
    sig = pd.DataFrame({"x": rng.normal(0, 1, 300)}, index=idx)
    size = pd.DataFrame({"x": 1.0}, index=idx)
    a = returns.speed_positions(sig, size, pd.Series({"x": 1.0}), ret)
    sig.iloc[-1] = 99                                                  # today's signal changes...
    b = returns.speed_positions(sig, size, pd.Series({"x": 1.0}), ret)
    assert np.isclose(a.iloc[-1, 0], b.iloc[-1, 0])                    # ...today's position doesn't


def test_costs_charged_on_changes_only():
    idx = pd.bdate_range("2020-01-01", periods=4)
    pos = pd.DataFrame({"x": [1.0, 1.0, -1.0, -1.0]}, index=idx)
    ret = pd.DataFrame({"x": [0.0] * 4}, index=idx)
    _, cost = returns.pnl(pos, ret, pd.Series({"x": 0.001}))
    assert np.allclose(cost["x"], [0.001, 0, 0.002, 0])                # open 1, hold, flip 2, hold


# ---------- step 5: attribution ----------

def test_worst_drawdown_dates():
    idx = pd.bdate_range("2020-01-01", periods=5)
    r = pd.Series([0.10, -0.20, -0.10, 0.50, 0.0], index=idx)          # peak day 1, trough day 3, back day 4
    w = attribution.worst_drawdown(r)
    assert w["peak"] == idx[0].date() and w["trough"] == idx[2].date() and w["recovered"] == idx[3].date()
    assert np.isclose(w["depth %"], 100 * (0.8 * 0.9 - 1))


# ---------- step 6: blend ----------

def test_blend_weights_sum_to_one_and_use_no_future():
    idx = pd.bdate_range("2010-01-01", periods=1100)
    net = pd.DataFrame(np.random.default_rng(6).normal(0.0002, 0.006, (1100, 5)), index=idx, columns=blend.SPEEDS)
    for rule in ["equal weight", "past Sharpe", "recent winners"]:
        w = blend.weights(net, rule).dropna()
        assert np.allclose(w.sum(axis=1), 1), rule
        later = net.copy(); later.iloc[-30:] = 0.05
        assert np.allclose(blend.weights(later, rule).iloc[:-30].fillna(0),
                           blend.weights(net, rule).iloc[:-30].fillna(0)), rule



# ---------- step 8: warning ----------

def test_conflict_is_zero_when_speeds_agree_and_grows_when_fast_turns():
    idx = pd.bdate_range("2020-01-01", periods=3)
    mk = lambda v: pd.DataFrame({"x": v}, index=idx)
    S = {"very slow": mk([1.0, 1.0, 1.0]), "very fast": mk([1.0, -1.0, -2.0]), "fast": mk([0.5, -1.0, -2.0])}
    c = warning.conflict(S)["x"].tolist()
    assert c == [0.0, 1.0, 2.0]                                   # agree, then fast turns against slow


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
