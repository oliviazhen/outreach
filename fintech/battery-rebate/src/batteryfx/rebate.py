"""Cheaper Home Batteries rebate rules, as small-scale technology certificates (STCs).

Rebate = certificates x STC price. Certificates = usable kWh x the STC factor for the install
month, with the 14-28 kWh portion weighted (60% under the May 2026 rules, 30% from 1 March 2027)
and, from 1 April 2027, only the first 25 kWh counted. Certificates are rounded down.

Sources: Clean Energy Regulator announcement of 11 December 2026 (subject to regulations being
made) and the published schedule and worked examples (SolarCalculator, December 2026).
"""
import math

STC_PRICE = 37.0

# New schedule: STC factor per quarter from Jan-Mar 2027 to Oct-Dec 2029, zero from 2030.
NEW_QUARTERLY = [5.7, 5.0, 4.4, 3.9, 3.4, 2.9, 2.4, 2.0, 1.7, 1.5, 1.3, 1.0]


def certificates(kwh: float, factor: float, tier_weight: float = 0.6, cap: float = 50.0) -> int:
    """Certificates for a battery of `kwh` usable capacity under one set of rules."""
    k = min(kwh, cap)
    raw = min(k, 14) * factor + max(0.0, min(k, 28) - 14) * factor * tier_weight
    return math.floor(raw + 1e-9)


def flat_certificates(kwh: float, factor: float) -> int:
    """Before 1 May 2026 there was no size tier: every kWh earned the full factor."""
    return math.floor(kwh * factor + 1e-9)


def rule(year: int, month: int) -> dict:
    """Rules in force for an install in (year, month), under the schedule announced 11 Dec 2026."""
    if year == 2026:
        return {"factor": 6.8, "tier_weight": 0.6, "cap": 50.0}
    q = (year - 2027) * 4 + (month - 1) // 3
    factor = NEW_QUARTERLY[q] if 0 <= q < len(NEW_QUARTERLY) else 0.0
    if year == 2027 and month <= 2:
        return {"factor": factor, "tier_weight": 0.6, "cap": 50.0}
    if year == 2027 and month == 3:
        return {"factor": factor, "tier_weight": 0.3, "cap": 50.0}
    return {"factor": factor, "tier_weight": 0.3, "cap": 25.0}


def rebate(kwh: float, year: int, month: int, stc_price: float = STC_PRICE) -> float:
    """Dollar rebate for a battery installed in (year, month)."""
    r = rule(year, month)
    return certificates(kwh, r["factor"], r["tier_weight"], r["cap"]) * stc_price
