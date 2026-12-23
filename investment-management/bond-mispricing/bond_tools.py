"""
Bond maths shared by every step: turning yields into prices, and fitting curves to prices.

Prices are "dirty" (what you actually pay) per $100 face value. Australian Treasury Bonds
pay half their coupon every six months.
"""

import numpy as np
import pandas as pd

BP = 0.0001


def coupon_dates(maturity: pd.Timestamp, start: pd.Timestamp) -> list[pd.Timestamp]:
    """Every coupon date after `start`, plus the last one on or before it (first in the list)."""
    out, k = [], 0
    while True:
        d = maturity - pd.DateOffset(months=6 * k)
        out.append(d)
        if d <= start:
            return out[::-1]
        k += 1


def cashflows(coupon: float, maturity: pd.Timestamp, day: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
    """Time to each payment (in half-years) and its size, for a bond held from `day`."""
    d = coupon_dates(maturity, day)
    first = (d[1] - day).days / (d[1] - d[0]).days          # part of a half-year to the next coupon
    n = len(d) - 1
    pay = np.full(n, coupon / 2)
    pay[-1] += 100
    return first + np.arange(n), pay


def price(y: float, tau: np.ndarray, pay: np.ndarray) -> float:
    """Dirty price from a yield in % a year, compounded half-yearly."""
    return float(pay @ (1 + y / 200) ** -tau)


def dv01(y: float, tau: np.ndarray, pay: np.ndarray) -> float:
    """Price lost when the yield rises by one basis point (0.01%)."""
    v = 1 + y / 200
    return float((pay * tau) @ v ** (-tau - 1) / 2 * BP)


# ---------- curve shapes: each returns a table of building blocks at times t (years) ----------

def ns_basis(t: np.ndarray, lam: float) -> np.ndarray:
    """Nelson-Siegel: level, slope and one hump."""
    x = t / lam
    s = -np.expm1(-x) / x
    return np.column_stack([np.ones_like(t), s, s - np.exp(-x)])


def sv_basis(t: np.ndarray, lam1: float, lam2: float) -> np.ndarray:
    """Svensson: Nelson-Siegel plus a second hump."""
    x = t / lam2
    return np.column_stack([ns_basis(t, lam1), -np.expm1(-x) / x - np.exp(-x)])


def spline_basis(t: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline: smooth joined pieces, straight beyond the last knot."""
    K, last = knots, knots[-1]
    cube = lambda k: np.maximum(t - k, 0) ** 3
    d = lambda k: (cube(k) - cube(last)) / (last - k)
    return np.column_stack([np.ones_like(t), t] + [(d(k) - d(K[-2])) / last ** 2 for k in K[:-2]])


def fit(basis: np.ndarray, t: np.ndarray, pay: np.ndarray, start: np.ndarray, target: np.ndarray,
        risk: np.ndarray, guess: np.ndarray, rounds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the curve that best prices every bond at once.

    basis   building blocks at each payment time      t, pay  every bond's payments, end to end
    start   where each bond's payments begin           target  market prices       risk  DV01s
    Returns the curve's weights and each bond's gap in basis points of yield
    (market yield minus curve yield: positive = cheap, negative = expensive).
    """
    beta = guess
    for _ in range(rounds):
        pv = pay * np.exp(-t * (basis @ beta))
        gap = (np.add.reduceat(pv, start) - target) / risk
        slope = np.add.reduceat(-(pv * t)[:, None] * basis, start) / risk[:, None]
        if not (np.isfinite(gap).all() and np.isfinite(slope).all()):
            return beta, np.full(len(target), np.nan)       # this shape can't fit these bonds
        beta = beta - np.linalg.lstsq(slope, gap, rcond=1e-5)[0]
    with np.errstate(over="ignore", invalid="ignore"):
        pv = pay * np.exp(-t * (basis @ beta))
    return beta, (np.add.reduceat(pv, start) - target) / risk
