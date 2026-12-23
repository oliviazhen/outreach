from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import clean_hkex as c
import parse_hkex as p

FIX = Path(__file__).parent / "fixtures"


def test_expiry_dates():
    assert c.expiry_date(date(2026, 12, 1)) == date(2026, 12, 30)
    assert c.expiry_date(date(2027, 1, 1)) == date(2027, 1, 28)
    assert c.expiry_date(date(2026, 2, 1)) == date(2026, 2, 26)


def test_trading_days_skip_christmas():
    # Dec 11 to Dec 30 2026, with Dec 25 and Dec 28 closed
    assert c.trading_days_between(date(2026, 12, 10), date(2026, 12, 30)) == 12


def test_black76_round_trip():
    price = c.black76_price(22400.0, 22600.0, 0.05, 0.18, 0.03, True)
    iv = c.black76_iv(np.array([price]), 22400.0, 22600.0, 0.05, 0.03, np.array([True]))
    assert abs(iv[0] - 0.18) < 1e-6


def test_fixture_day_matches_hkex_iv():
    opt = p.parse_options(FIX / "hsio261210.htm")
    fut = p.parse_futures(FIX / "hsif261210.htm")
    surface, _ = c.clean(opt, fut)
    atm = surface[(surface["contract_month"] == date(2026, 12, 1)) & (surface["strike"] == 22400)]
    assert len(atm) == 2
    assert (atm["fwd"] == 22400).all()
    # HKEX rounds IV to whole points, so allow one point either way
    assert ((atm["iv_b76"] - atm["iv_hkex"]).abs() < 0.01).all()
    # deep in-the-money prices are mostly intrinsic value, so judge the smile on OTM options
    assert surface.loc[surface["otm"], "iv_b76"].between(0.05, 1.0).all()
