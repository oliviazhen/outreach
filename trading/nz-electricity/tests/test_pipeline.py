import numpy as np
import pandas as pd
import pytest

from nzgap import cost, gap, load, stress, triggers


def _hh(gaps, ota=None, start="2023-01-01"):
    n = len(gaps)
    dates = pd.date_range(start, periods=(n + 47) // 48, freq="D").repeat(48)[:n]
    periods = np.tile(np.arange(1, 49), (n + 47) // 48)[:n]
    ben = np.full(n, 100.0)
    ota = ben + np.array(gaps, dtype=float) if ota is None else np.array(ota, dtype=float)
    df = pd.DataFrame({"date": dates, "period": periods, "ota": ota, "ben": ben})
    df["gap"] = df["ota"] - df["ben"]
    df["rtp"] = True
    df["hour"] = (df["period"] - 1) // 2
    df["month"] = df["date"].dt.month
    return df


def test_column_matching_handles_other_names():
    cols = load._match_columns(["Trading_date", "Trading_period", "Node", "Price"])
    assert cols == {"date": "Trading_date", "period": "Trading_period", "node": "Node", "price": "Price"}


def test_column_matching_errors_clearly():
    with pytest.raises(ValueError, match="Could not find columns"):
        load._match_columns(["foo", "bar"])


def test_dates_iso_and_day_first():
    iso = load._parse_dates(pd.Series(["2026-12-01", "2026-12-02"]))
    nz = load._parse_dates(pd.Series(["01/12/2026", "02/12/2026"]))
    assert iso.iloc[0] == pd.Timestamp("2026-12-01")
    assert nz.iloc[1] == pd.Timestamp("2026-12-02")


def test_gap_events_finds_runs():
    g = [0, 150, 160, 0, 0, -120, 0]
    ev = gap.gap_events(_hh(g), threshold=100)
    assert len(ev) == 2
    assert ev["half_hours"].tolist() == [2, 1]
    assert ev["direction"].tolist() == ["Otahuhu dearer", "Benmore dearer"]


def test_frequency_shares():
    f = gap.frequency_table(_hh([0, 30, -30, 0]), thresholds=[20])
    assert f.loc[f["period"] == "all", "abs_gap_over_20_pct"].iloc[0] == pytest.approx(50)


def test_episodes_merge_close_days():
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    daily = pd.DataFrame({"max_avg": [100, 400, 100, 400, 100, 100, 100, 100, 500, 100],
                          "gap_mean": 0.0, "gap_abs_max": 0.0}, index=idx)
    eps = stress.episodes(daily, daily["max_avg"] > 300, merge_days=3)
    assert len(eps) == 2
    assert eps["days_stressed"].tolist() == [2, 1]


def test_triggers_do_not_look_ahead():
    idx = pd.date_range("2015-01-01", periods=1500, freq="D")
    price = np.full(len(idx), 100.0)
    price[1400] = 5000
    daily = pd.DataFrame({"max_avg": price, "log_price": np.log(price)}, index=idx)
    sig = triggers.build_signals(daily)
    assert not sig.loc[idx[1400], "volatility"]
    assert sig.loc[idx[1401], "volatility"]


def test_cost_scales_with_position():
    hh = _hh([10] * 48 * 31 + [30] * 48 * 28, start="2024-01-01")
    m = cost.monthly_gap_cost(hh, position_mw=12)
    assert m["change_vs_prev"].iloc[1] == pytest.approx(20)
    assert m["dollars_vs_prev"].iloc[1] == pytest.approx(20 * 12 * 28 * 24)
