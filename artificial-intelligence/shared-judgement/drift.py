"""Problem 2: spotting the week one bank's AI starts getting things wrong.   python drift.py

People re-check 20 of each bank's AI decisions every week. In one bank something changes and the AI is wrong more often.
Both checks see the same reviews and are set to raise a false alarm in about one quiet year in ten, across all ten banks.
  Quarterly report: adds up each bank's reviews every 13 weeks.
  Weekly watch:     a running score for each bank that climbs when mistakes come faster than usual (a CUSUM).
"""
import json
import sys

import numpy as np

BANKS, WEEKS, REVIEWS, DECISIONS, START = 10, 52, 20, 200, 13


def year(rng, change: bool) -> dict:
    usual = rng.uniform(0.03, 0.06, BANKS)
    rate = np.repeat(usual[:, None], START + WEEKS, 1)
    bank, week, jump = int(rng.integers(BANKS)), int(rng.integers(4, 36)), float(rng.uniform(0.06, 0.15))
    if change:
        rate[bank, START + week:] += jump
    return {"seen": rng.binomial(REVIEWS, rate), "bank": bank if change else None, "week": week if change else None, "jump": jump, "rate": rate}


def running(seen: np.ndarray) -> np.ndarray:
    """Each bank's score. The first 13 weeks teach it what's usual for that bank, shared a little across banks."""
    base = (seen[:, :START].sum(1) + 0.045 * 200) / (START * REVIEWS + 200)
    worse = base + 0.08
    up, down = np.log(worse / base), np.log((1 - worse) / (1 - base))
    s, out = np.zeros(BANKS), []
    for w in range(START, START + WEEKS):
        s = np.maximum(0, s + seen[:, w] * up + (REVIEWS - seen[:, w]) * down)
        out.append(s)
    return np.array(out).T


def quarters(seen: np.ndarray) -> np.ndarray:
    base = (seen[:, :START].sum(1) + 0.045 * 200) / (START * REVIEWS + 200)
    q = seen[:, START:].reshape(BANKS, 4, 13).sum(2)
    n = 13 * REVIEWS
    return (q - n * base[:, None]) / np.sqrt(n * base * (1 - base) * (1 + n / 460))[:, None]


def limits(rng, runs: int = 4000) -> tuple:
    q = [year(rng, False)["seen"] for _ in range(runs)]
    return float(np.quantile([running(s).max() for s in q], 0.9)), float(np.quantile([quarters(s).max() for s in q], 0.9))


def caught(y: dict, h: float, z: float) -> tuple:
    """Weeks from the change to the right alarm. None if not caught that year."""
    a = np.flatnonzero(running(y["seen"])[y["bank"]] >= h)
    a = a[a >= y["week"]]
    b = [13 * (i + 1) - 1 for i in range(4) if quarters(y["seen"])[y["bank"], i] >= z and 13 * (i + 1) - 1 >= y["week"]]
    return (int(a[0]) - y["week"] + 1 if len(a) else None), (b[0] - y["week"] + 1 if b else None)


if __name__ == "__main__":
    lo, hi = (int(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (1000, 3000)
    h, z = limits(np.random.default_rng(7))
    ys = [year(np.random.default_rng(s), True) for s in range(lo, hi)]
    c = [caught(y, h, z) for y in ys]
    quiet = [year(np.random.default_rng(10**6 + s), False)["seen"] for s in range(lo, hi)]
    left = np.array([WEEKS - y["week"] for y in ys])
    wk = [np.array([v if v is not None else l for v, l in zip([x[i] for x in c], left)]) for i in (0, 1)]        # not caught counts as the rest of the year
    extra = np.array([y["jump"] * DECISIONS for y in ys])
    res = {"limit": h, "quarter_limit": z, "caught": [round(float(np.mean([x[i] is not None for x in c])), 3) for i in (0, 1)], "weeks": [float(np.median(w)) for w in wk], "extra_mistakes": [round(float(np.mean(w * extra))) for w in wk],
           "false_alarm": [round(float(np.mean([running(q).max() >= h for q in quiet])), 3), round(float(np.mean([quarters(q).max() >= z for q in quiet])), 3)], "years": len(ys)}
    print(res)
    if lo >= 1000:
        json.dump(res, open("outputs/drift.json", "w"))
