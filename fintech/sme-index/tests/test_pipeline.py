import numpy as np
import pandas as pd
import pytest

from smeindex import config as C
from smeindex import stage1_data, stage2_calendar, stage3_sampling, stage4_trend


@pytest.fixture(scope="module")
def panel():
    return stage1_data.load_panel()


# --- Stage 1: data ---
def test_panel_shape_and_checks(panel):
    assert panel.shape == (66, 16)
    assert stage1_data.check_panel(panel) == []


def test_tooltip_values_methodology_vintage():
    abs_ = stage1_data.load_abs()
    # Values shown in the chart tooltips on Shift's methodology page.
    assert abs(abs_.loc["2022-12-31", "index_sep2026_vintage"] - 50.1) <= 0.05 + 1e-9
    assert abs(abs_.loc["2022-12-31", "abs_hours_worked_3m_saar"] - 5.7) <= 0.05 + 1e-9
    assert abs(abs_.loc["2023-12-31", "index_sep2026_vintage"] - 47.8) <= 0.05 + 1e-9
    assert abs(abs_.loc["2023-12-31", "abs_hsi_discretionary_6m_saar"] - 1.0) <= 0.05 + 1e-9
    assert abs(abs_.loc["2025-09-30", "index_sep2026_vintage"] - 52.1) <= 0.05 + 1e-9


# --- Stage 2: calendar ---
def test_weekday_counts():
    idx = pd.DatetimeIndex(["2024-02-29", "2026-11-30"])
    months = pd.date_range("2024-02-29", "2024-02-29", freq="ME")
    assert np.busday_count("2024-02-01", "2024-03-01") == 21      # Feb 2024
    assert np.busday_count("2026-11-01", "2026-12-01") == 21      # Nov 2026
    X = stage2_calendar.calendar_regressors(idx)
    assert list(X.columns) == ["cal_days", "cal_weekdays"]


def test_adjustment_keeps_mean(panel):
    X = stage2_calendar.calendar_regressors(panel.index)
    res = stage2_calendar.fit_calendar(panel.national, X)
    adj = stage2_calendar.adjust(panel.national, X, res)
    assert abs(adj.mean() - panel.national.mean()) < 1e-9


def test_dm_test_sign():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 2, 200)
    model = rng.normal(0, 1, 200)
    t, p = stage2_calendar.dm_test(base, model)
    assert t > 0 and p < 0.05


# --- Stage 3: sampling formula ---
def test_sampling_formula_known_value():
    # 40/20/40 split, n=6000, no design effect: var = 2500*0.8/6000
    v = stage3_sampling.monthly_var(50, 6000, p_flat=0.2, deff=1.0)
    assert v == pytest.approx(2500 * 0.8 / 6000)


def test_rolling_average_shrinks_level_se():
    se = stage3_sampling.published_se(50, 6000, rho=0.0)
    assert se["se_level"] == pytest.approx(se["se_month"] / np.sqrt(3))
    assert se["se_change"] == pytest.approx(se["se_month"] * np.sqrt(2) / 3)


# --- Stage 4: state-space model recovers known parameters on simulated data ---
def test_rolling_local_level_recovers_params():
    rng = np.random.default_rng(1)
    n, s2_level, s2_noise = 600, 0.2, 4.0
    mu = 50 + np.cumsum(rng.normal(0, np.sqrt(s2_level), n))
    m = mu + rng.normal(0, np.sqrt(s2_noise), n)
    y = pd.Series(m).rolling(3).mean().dropna().reset_index(drop=True)
    res = stage4_trend.fit(y)
    assert res.params[0] == pytest.approx(s2_level, rel=0.6)
    assert res.params[1] == pytest.approx(s2_noise, rel=0.25)
