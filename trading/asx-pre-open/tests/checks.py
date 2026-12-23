"""
Tests for the ASX pre-open project. Each test builds a small made-up example
where the right answer is known, so a failure points at one piece of logic.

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
overnight = step("2_overnight.py")
direction = step("3_direction.py")
magnitude = step("4_magnitude.py")
backtest = step("5_backtest.py")


# ---------- step 1: cleaning ----------

def test_dates_are_month_first(tmp_path):
    """03/04/2020 must read as 4 March, not 3 April; commas in prices are handled."""
    f = tmp_path / "x.csv"
    f.write_text('"Date","Price"\n"03/04/2020","8,851.70"\n"03/03/2020","8,800.00"\n')
    s = cleaning.read_investing(f)
    assert s.index[0] == pd.Timestamp("2020-03-03")
    assert s.index[1] == pd.Timestamp("2020-03-04")
    assert s.iloc[1] == 8851.70


def test_todays_row_is_dropped(tmp_path):
    today = cleaning.TODAY
    f = tmp_path / "x.csv"
    f.write_text(f'"Date","Price"\n"{today:%m/%d/%Y}","2"\n"{today - pd.Timedelta(days=1):%m/%d/%Y}","1"\n')
    s = cleaning.read_investing(f)
    assert today not in s.index and len(s) == 1


def test_open_column_is_never_used():
    """The ASX 'Open' equals yesterday's close on ~94% of days: no step may read it."""
    for f in ["1_cleaning.py", "2_overnight.py", "3_direction.py", "4_magnitude.py", "5_backtest.py", "6_sheet.py"]:
        code = (ROOT / f).read_text()
        assert '["Open"]' not in code and "'Open'" not in code, f"{f} reads the Open column"


# ---------- step 2: overnight alignment ----------

def _us_prices():
    days = pd.bdate_range("2026-03-23", "2026-04-10").drop(pd.Timestamp("2026-04-03"))  # US Good Friday
    return pd.Series(100 * np.exp(np.arange(len(days)) * 0.01), index=days)


def test_known_before_never_uses_same_day():
    p = _us_prices()
    asx_days = pd.DatetimeIndex(["2026-03-31", "2026-04-01"])
    _, used = overnight.known_before(p, asx_days)
    assert (used < asx_days).all()
    assert used[0] == pd.Timestamp("2026-03-30")


def test_monday_uses_friday():
    p = _us_prices()
    _, used = overnight.known_before(p, pd.DatetimeIndex(["2026-03-30"]))
    assert used[0] == pd.Timestamp("2026-03-27")


def test_holiday_sessions_add_up():
    """ASX shut Fri 3 and Mon 6 Apr: Tue 7 Apr must add up the Thu 2 and Mon 6 Apr US sessions."""
    p = _us_prices()
    asx_days = pd.DatetimeIndex(["2026-04-01", "2026-04-02", "2026-04-07"])
    m = overnight.overnight_moves(asx_days, {"dsp": p})
    lp = np.log(p)
    assert np.isclose(m.loc["2026-04-07", "dsp"], lp["2026-04-06"] - lp["2026-04-01"])


# ---------- steps 3-4: walk-forward, no look-ahead ----------

def _fake_overnight(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2013-01-01", periods=n)
    x = pd.DataFrame({"dsp": rng.normal(0, 0.01, n), "dvix": rng.normal(0, 0.05, n),
                      "daud": rng.normal(0, 0.005, n)}, index=idx)
    x["ret"] = 0.3 * x["dsp"] + rng.normal(0, 0.008, n)
    x["vix"] = 15.0
    x["iv_var"] = (x["vix"] / 100) ** 2 / 252
    return x


def test_direction_recovers_a_known_beta():
    x = _fake_overnight(5000)
    b = direction.fit(100 * x[direction.FULL].to_numpy(), 100 * x["ret"].to_numpy())
    assert abs(b[1] - 0.3) < 0.03


def test_direction_walk_forward_has_no_look_ahead():
    """Changing the LAST day's return must not change any earlier prediction."""
    x = _fake_overnight() * 1
    x[["ret"] + direction.FULL] *= 100
    p1, _ = direction.walk_forward(x, direction.FULL)
    x.iloc[-1, x.columns.get_loc("ret")] = 1e6
    p2, _ = direction.walk_forward(x, direction.FULL)
    assert np.allclose(p1.iloc[:-1].dropna(), p2.iloc[:-1].dropna())


def test_magnitude_uses_yesterdays_vix(monkeypatch, tmp_path):
    x = _fake_overnight()
    x["vix"] = np.arange(len(x), dtype=float) + 10
    (tmp_path / "data_clean").mkdir()
    x.rename_axis("date").to_csv(tmp_path / "data_clean" / "asx_overnight.csv")
    monkeypatch.setattr(magnitude, "CLEAN", tmp_path / "data_clean")
    m = magnitude.load()
    assert (m["iv"] == m["vix"] - 1).all()          # iv is the day before's VIX


def test_smearing_is_unbiased():
    """Back from logs, the average forecast variance should match the average actual."""
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000)])
    y = X @ np.array([1.0, 0.5]) + rng.standard_t(4, size=20000) * 0.8
    b, smear = magnitude.fit(X, y)
    forecast = magnitude.vol(X, b, smear) ** 2
    assert abs(forecast.mean() / np.exp(y).mean() - 1) < 0.05


# ---------- step 5: option seller's P&L ----------

def test_pnl_zero_when_move_is_as_priced():
    iv = pd.Series([15.0])
    ret = pd.Series([np.sqrt(15 ** 2 / 252) / 100])
    assert abs(backtest.option_pnl(iv, ret).iloc[0]) < 1e-12


def test_pnl_signs():
    iv = pd.Series([15.0, 15.0, 15.0])
    ret = pd.Series([0.0, 0.003, -0.03])                 # no move, small up, big down
    pnl = backtest.option_pnl(iv, ret)
    assert pnl.iloc[0] > pnl.iloc[1] > 0 > pnl.iloc[2]   # calm earns most; big move loses
    assert np.isclose(backtest.option_pnl(iv, -ret), pnl).all()   # direction doesn't matter


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))