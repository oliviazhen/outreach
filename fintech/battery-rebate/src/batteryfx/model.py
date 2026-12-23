"""Measure the response to the 1 May 2026 rebate cut, then scale it to the 2027 cuts.

Month index 0 = July 2025 ... 15 = October 2026 (the data runs to 31 October 2026).
Forecast months run October 2026 to June 2027 (nine months).
"""
from dataclasses import dataclass

import numpy as np

from .rebate import STC_PRICE, certificates, flat_certificates

# Plenti calibration: $204m of 1H27 renewable originations over the batteries installed
# in Australia from April to September 2026 (234,168), i.e. about $870 per battery.
PLENTI_1H27_RENEWABLES = 204e6
DEFAULT_PER_BATTERY = 870.0
EAST_STATES = ["NSW", "VIC", "QLD", "SA"]
FORECAST_MONTHS = ["2026-10", "2026-11", "2026-12", "2027-01", "2027-02", "2027-03", "2027-04", "2027-05", "2027-06"]
QUARTERS = [("Q3 FY27", "Oct-Dec 2026", 0), ("Q4 FY27", "Jan-Mar 2027", 3), ("Q1 FY28", "Apr-Jun 2027", 6)]


@dataclass
class Response:
    """What happened around the 2026 rebate changes, for one monthly series."""
    pre: float          # normal before the cut: mean of Oct 2025, Nov 2025, Feb 2026
    post: float         # new normal: mean of Jul and Aug 2026
    rush: float         # extra in Mar + Apr 2026 above `pre`
    rush_months: float  # rush in months of `pre`
    share_first: float  # share of the rush in the earlier month (March)
    dip1: float         # May 2026 shortfall below `post`, as a share
    dip2: float         # June 2026 shortfall below `post`, as a share
    level: float        # post / pre - 1
    dec: float          # Dec 2025 vs Oct-Nov 2025, before the 1 Jan 2026 step-down
    jan: float          # Jan 2026 vs `pre` (step-down and holidays together)


def measure(v) -> Response:
    v = np.asarray(v, dtype=float)
    pre = v[[3, 4, 7]].mean()
    post = v[[12, 13]].mean()
    rush = (v[8] - pre) + (v[9] - pre)
    return Response(
        pre=pre, post=post, rush=rush, rush_months=rush / pre, share_first=(v[8] - pre) / rush,
        dip1=(post - v[10]) / post, dip2=(post - v[11]) / post, level=post / pre - 1,
        dec=v[5] / v[[3, 4]].mean() - 1, jan=v[6] / pre - 1,
    )


@dataclass
class Region:
    inst: np.ndarray
    mwh: np.ndarray
    size_feb: float   # average kWh in Feb 2026
    size_now: float   # average kWh, Jul-Sep 2026
    I: Response
    C: Response


def region(inst, kwh) -> Region:
    inst = np.asarray(inst, dtype=float)
    kwh = np.asarray(kwh, dtype=float)
    return Region(
        inst=inst, mwh=kwh / 1000, size_feb=kwh[7] / inst[7],
        size_now=kwh[12:15].sum() / inst[12:15].sum(),
        I=measure(inst), C=measure(kwh / 1000),
    )


@dataclass
class Stakes:
    may26: float   # $ lost per battery at the 1 May 2026 cut
    jan26: float   # $ lost at the 1 Jan 2026 step-down
    jan27: float   # $ lost at the 1 Jan 2027 step-down
    rush27: float  # $ lost across the 1 Mar and 1 Apr 2027 changes
    total27: float # $ lost from Dec 2026 to Apr 2027
    k_dec: float
    k_rush: float
    k_level: float


def stakes(r: Region, price: float = STC_PRICE) -> Stakes:
    """Dollars at stake for today's average battery, 2027 cuts against their 2026 equivalents."""
    s = r.size_now
    may26 = (flat_certificates(s, 8.4) - certificates(s, 6.8, 0.6, 50)) * price
    jan26 = (flat_certificates(r.size_feb, 9.3) - flat_certificates(r.size_feb, 8.4)) * price
    s0 = certificates(s, 6.8, 0.6, 50)   # Dec 2026
    s1 = certificates(s, 5.7, 0.6, 50)   # Jan-Feb 2027
    s3 = certificates(s, 5.0, 0.3, 25)   # from 1 Apr 2027
    jan27, rush27, total27 = (s0 - s1) * price, (s1 - s3) * price, (s0 - s3) * price
    return Stakes(may26, jan26, jan27, rush27, total27, jan27 / jan26, rush27 / may26, total27 / may26)


def forecast(m: Response, k: Stakes, u: float = 1.0) -> np.ndarray:
    """Nine months, Oct 2026 to Jun 2027. `u` scales how strongly buyers react (1 = by dollars)."""
    b = m.post
    b2 = b * (1 + m.level * k.k_level * u)
    extra = m.rush_months * k.k_rush * u * b
    return np.array([
        b, b,
        b * (1 + m.dec * k.k_dec * u),            # Dec 2026: rush before the 1 Jan step-down
        b * (1 + m.jan),                          # Jan 2027: as Jan 2026 (holidays included)
        b + extra * m.share_first,                # Feb 2027
        b + extra * (1 - m.share_first),          # Mar 2027
        b2 * (1 - m.dip1 * k.k_rush * u),         # Apr 2027
        b2 * (1 - m.dip2 * k.k_rush * u),         # May 2027
        b2,                                       # Jun 2027
    ])


def range_multipliers(regions: dict) -> tuple:
    """Weakest and strongest rush among the eastern mainland states, relative to Australia."""
    a = regions["AUS"].I.rush_months
    r = [regions[s].I.rush_months / a for s in EAST_STATES]
    return min(r), max(r)


def quarters(aus: Region, lo_hi: tuple, u: float = 1.0, per_battery: float = DEFAULT_PER_BATTERY) -> list:
    """Plenti renewable originations by financial quarter, Australia-wide."""
    k = stakes(aus)
    fi, fc = forecast(aus.I, k, u), forecast(aus.C, k, u)
    lo_c, hi_c = (forecast(aus.C, k, u * m) for m in lo_hi)
    per_kwh = per_battery / aus.size_now
    to_dollars = lambda mwh: mwh * 1000 * per_kwh
    rows = []
    for name, label, i in QUARTERS:
        c, n = fc[i:i + 3].sum(), fi[i:i + 3].sum()
        lo, hi = sorted([lo_c[i:i + 3].sum(), hi_c[i:i + 3].sum()])
        rows.append({
            "quarter": name, "months": label,
            "installs": n, "avg_kwh": c * 1000 / n, "mwh": c, "per_kwh": per_kwh,
            "originations": to_dollars(c), "low": to_dollars(lo), "high": to_dollars(hi),
            "no_change": to_dollars(aus.C.post * 3), "vs_no_change": c / (aus.C.post * 3) - 1,
            "count_only": n * per_battery,
        })
    return rows
