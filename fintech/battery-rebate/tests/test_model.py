import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from batteryfx.load import STATES, load_postcodes, monthly_by_state, state_of  # noqa: E402
from batteryfx.model import forecast, quarters, range_multipliers, region, stakes  # noqa: E402
from batteryfx.rebate import certificates, rebate  # noqa: E402


@pytest.fixture(scope="module")
def regions():
    m = monthly_by_state(load_postcodes())
    out = {}
    for s in ["AUS"] + STATES:
        d = m[m.state == s].sort_values("month")
        out[s] = region(d.inst.values, d.kwh.values)
    return out


@pytest.mark.parametrize("kwh,now,later", [(5, 1258, 925), (10, 2516, 1850), (13.5, 3367, 2479), (27, 5476, 3182)])
def test_rebate_matches_published_examples(kwh, now, later):
    assert rebate(kwh, 2026, 12) == now
    assert rebate(kwh, 2027, 4) == later


def test_cap_and_march_tier():
    assert certificates(30, 5.0, 0.3, 25) == certificates(25, 5.0, 0.3, 25)
    assert rebate(20, 2027, 3) < rebate(20, 2027, 2)   # 14-28 kWh tier halves on 1 March 2027
    assert rebate(10, 2027, 3) == rebate(10, 2027, 2)  # small batteries unaffected in March
    assert rebate(10, 2030, 1) == 0                    # program closes after 2029


@pytest.mark.parametrize("pc,state", [("2000", "NSW"), ("2600", "ACT"), ("3000", "VIC"), ("4000", "QLD"),
                                      ("5000", "SA"), ("6000", "WA"), ("7000", "TAS"), ("0800", "NT")])
def test_state_mapping(pc, state):
    assert state_of(pc) == state


def test_totals_match_file():
    pc = load_postcodes()
    assert int(pc["inst"].sum()) == 582_649
    assert (pc.state == "OTHER").sum() == 0


def test_states_sum_to_national(regions):
    total = sum(regions[s].inst.sum() for s in STATES)
    assert total == pytest.approx(regions["AUS"].inst.sum())


def test_measured_rush(regions):
    a = regions["AUS"]
    assert a.I.rush == pytest.approx(65_619, abs=1)
    assert a.I.rush_months == pytest.approx(1.69, abs=0.01)
    assert a.I.level == pytest.approx(-0.20, abs=0.01)
    assert a.C.level == pytest.approx(-0.26, abs=0.01)
    assert regions["WA"].I.rush_months < 0.5 * a.I.rush_months  # WA's own scheme damped the rush


def test_stakes(regions):
    k = stakes(regions["AUS"])
    assert k.may26 == 2664
    assert k.rush27 == 1221


def test_forecast_is_flat_with_no_reaction(regions):
    a = regions["AUS"]
    k = stakes(a)
    f = forecast(a.I, k, u=0)
    assert f[0] == pytest.approx(a.I.post)
    assert f[5] == pytest.approx(a.I.post)  # no rush without a reaction


def test_quarters_match_the_page(regions):
    q = quarters(regions["AUS"], range_multipliers(regions))
    got = [round(r["originations"] / 1e6) for r in q]
    assert got == [90, 109, 60]
    assert [round(r["count_only"] / 1e6) for r in q] == [86, 95, 66]
    assert all(r["low"] <= r["originations"] <= r["high"] for r in q)
