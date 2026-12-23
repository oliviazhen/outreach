"""Checks that the core calculations do what they say."""
import numpy as np
import pandas as pd

from kospivol import backtest as bt
from kospivol.data import ANNUAL, HORIZON, add_realised
from kospivol.forecast import walk_forward
from kospivol.updown import add_updown


def _toy(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    ret = pd.Series(rng.normal(0, 0.01, n), index=idx)
    return pd.DataFrame({"ret": ret})


def test_rv_fwd_covers_next_21_days():
    d = add_realised(_toy())
    t = 100
    nxt = d["ret"].iloc[t + 1 : t + 1 + HORIZON]
    expected = 100 * np.sqrt((nxt ** 2).sum() * ANNUAL / HORIZON)
    assert np.isclose(d["rv_fwd"].iloc[t], expected)
    assert d["rv_fwd"].iloc[-HORIZON:].isna().all()          # future unknown at the end


def test_past_windows_end_today():
    d = add_realised(_toy())
    t = 100
    past = d["ret"].iloc[t - 21 : t + 1]                     # 22 days ending today
    assert np.isclose(d["rv_m"].iloc[t], 100 * np.sqrt((past ** 2).mean() * ANNUAL))


def test_up_and_down_add_up():
    d = add_updown(add_realised(_toy()))
    x = d.dropna(subset=["rv_fwd"])
    assert np.allclose(x["rv_fwd_up"] ** 2 + x["rv_fwd_down"] ** 2, x["rv_fwd"] ** 2)
    assert x["up_share"].between(0, 1).all()


def test_walk_forward_never_sees_the_future():
    d = add_realised(_toy()).dropna()
    d["iv"] = d["rv_m"] + 2
    f1 = walk_forward(d, first_train=600)
    # scramble every target after the first forecast date: earlier forecasts must not change
    d2 = d.copy()
    cut = f1.index[0]
    later = d2.index > cut
    d2.loc[later, "rv_fwd"] = d2.loc[later, "rv_fwd"].sample(frac=1, random_state=1).values
    f2 = walk_forward(d2, first_train=600)
    cols = ["har", "har_iv", "har_iv_down"]
    # the first 21 forecasts use a fit on rows up to 600-21: identical
    assert np.allclose(f1[cols].iloc[:HORIZON], f2[cols].iloc[:HORIZON])


def test_variance_swap_pnl():
    f = pd.DataFrame({"implied": [400.0], "actual": [225.0], "har_iv": [300.0]},
                     index=pd.to_datetime(["2020-01-01"]))
    t = bt.trades(f, cost=1.0)
    # K = 20, RV = 15: (400 - 225) / 40 - 1 = 3.375
    assert np.isclose(t["pnl_always"].iloc[0], 3.375)
    assert bool(t["trade"].iloc[0])                          # forecast 17.3 < 20, so sell


def test_overnight_vix_uses_the_us_session_after_the_korean_close():
    from kospivol.vix import add_overnight_vix
    kr = pd.DataFrame({"ret": 0.0}, index=pd.to_datetime(["2024-08-01", "2024-08-02", "2024-08-05"]))
    us = pd.Series([10.0, 11.0, 22.0, 33.0],
                   index=pd.to_datetime(["2024-07-31", "2024-08-01", "2024-08-02", "2024-08-05"]))
    out = add_overnight_vix(kr, us)
    # Korean Thu 1 Aug -> next open Fri 2 Aug: US Thu 1 Aug session (10 -> 11)
    assert np.isclose(out["dvix"].iloc[0], np.log(11 / 10))
    # Korean Fri 2 Aug -> next open Mon 5 Aug: US Fri 2 Aug session (11 -> 22), not Mon 5 Aug
    assert np.isclose(out["dvix"].iloc[1], np.log(22 / 11))
    assert np.isnan(out["dvix"].iloc[2])                     # no next Korean day yet


def test_preopen_overnight_moves_cover_the_right_sessions():
    from kospivol.preopen import overnight_moves
    kr = pd.to_datetime(["2024-08-01", "2024-08-02", "2024-08-05"])          # Thu, Fri, Mon in Seoul
    us = pd.Series([100.0, 101.0, 99.0, 90.0],
                   index=pd.to_datetime(["2024-07-31", "2024-08-01", "2024-08-02", "2024-08-05"]))
    m = overnight_moves(kr, {"dsp": us})
    # Thu in Seoul -> Fri open: US Thu session (100 -> 101)
    assert np.isclose(m["dsp"].iloc[0], np.log(101 / 100))
    # Fri in Seoul -> Mon open: US Fri session only (101 -> 99), never Monday's US close
    assert np.isclose(m["dsp"].iloc[1], np.log(99 / 101))


def test_preopen_holiday_adds_up_missed_sessions():
    from kospivol.preopen import overnight_moves
    kr = pd.to_datetime(["2024-09-13", "2024-09-19"])                         # Chuseok closes Seoul in between
    us = pd.Series([100.0, 102.0, 104.0, 95.0, 97.0],
                   index=pd.to_datetime(["2024-09-12", "2024-09-13", "2024-09-16", "2024-09-17", "2024-09-18"]))
    m = overnight_moves(kr, {"dsp": us})
    assert np.isclose(m["dsp"].iloc[0], np.log(97 / 100))                    # Thu 12 Sep close -> Wed 18 Sep close
