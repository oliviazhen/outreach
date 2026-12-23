"""Tests for stages 4 to 8 using made-up numbers with known answers."""
import numpy as np
import pandas as pd

import forecast as fc
from backtest import b76_delta
from clean_hkex import black76_price
from surface import smile_variance
from vol_tools import hac_ols, mincer_zarnowitz, qlike, realised_vol


def test_smile_variance_recovers_flat_vol():
    # with the same 20% vol at every strike, the VIX-style formula should give back about 20%
    F, T = 22400.0, 30 / 365
    strikes = np.arange(14000, 32001, 200.0)
    rows = [{"strike": K, "cp": cp, "fwd": F, "tau": T,
             "close": float(black76_price(F, K, T, 0.20, 0.03, cp == "C"))}
            for K in strikes for cp in "CP"]
    var = smile_variance(pd.DataFrame(rows))
    assert abs(np.sqrt(var) - 0.20) < 0.003


def test_realised_vol_constant_returns():
    ret = pd.Series([0.01, -0.01] * 30)
    rv = realised_vol(ret)
    assert abs(rv["rv_past"].iloc[-1] - 100 * np.sqrt(0.0001 * 252)) < 1e-9
    assert rv["rv_fwd"].iloc[-21:].isna().all()   # no future data at the end


def test_qlike_zero_when_right_and_punishes_under_prediction():
    assert qlike([0.04], [0.04])[0] == 0
    assert qlike([0.04], [0.02])[0] > qlike([0.04], [0.08])[0]


def test_hac_ols_coefficients_match_plain_ols():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(300), rng.normal(size=300)])
    y = X @ [1.0, 2.0] + rng.normal(size=300)
    assert np.allclose(hac_ols(y, X)["params"], np.linalg.lstsq(X, y, rcond=None)[0])


def test_mincer_zarnowitz_on_unbiased_forecast():
    rng = np.random.default_rng(1)
    f = rng.uniform(0.01, 0.09, 2000)
    mz = mincer_zarnowitz(f + rng.normal(0, 0.005, 2000), f, lags=1)
    assert abs(mz["beta"] - 1) < 0.05 and mz["p_unbiased"] > 0.01


def test_expanding_forecasts_never_look_ahead():
    rng = np.random.default_rng(2)
    n = 1200
    d = pd.DataFrame({"date": pd.bdate_range("2010-01-01", periods=n), "layer": "long",
                      "ret": rng.normal(0, 0.012, n), "iv": rng.uniform(15, 30, n),
                      "rv_past": rng.uniform(10, 30, n), "rv_fwd": rng.uniform(10, 30, n)})
    base = fc.expanding_forecasts(fc.features(d), fc.MIN_TRAIN)
    i = base["f_har"].first_valid_index() + 30
    changed = d.copy()
    changed.loc[i - 20:, "rv_fwd"] = 99.0      # outcomes not yet known on day i
    again = fc.expanding_forecasts(fc.features(changed), fc.MIN_TRAIN)
    assert np.isclose(base.loc[i, "f_har"], again.loc[i, "f_har"])


def test_straddle_delta_is_near_zero_at_the_money():
    F = K = 22400.0
    total = b76_delta(F, K, 20 / 365, 0.2, True) + b76_delta(F, K, 20 / 365, 0.2, False)
    assert abs(total) < 0.05
