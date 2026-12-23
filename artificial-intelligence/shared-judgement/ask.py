"""Problem 1: when a new bank joins, which cases can the AI decide, and which need a person?   python ask.py

The model starts from what other banks have in common, then shifts towards the new bank as its people make decisions.
It acts only when confident. The confidence it needs is set by pretending each existing bank is new.
"""
import json
import sys

import numpy as np

from banks import a_bank, cases, fit, sigmoid

SEEN, LIMIT = [0, 10, 25, 50, 100, 200, 400], 0.05
CUTS = np.r_[np.linspace(0.5, 0.995, 100), 1.01]


def belief(weights: np.ndarray) -> tuple:
    """What banks have in common, and how much they differ."""
    m = weights.mean(0)
    v = weights.var(0, ddof=1) + 0.02
    return m, np.diag(1 / v)


def chance(X, b, V):
    """Chance of approval, pulled towards 50% where the model is unsure."""
    return sigmoid((X @ b) / np.sqrt(1 + np.pi / 8 * np.einsum("ij,jk,ik->i", X, V, X)))


def world(seed: int, keep: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    old = [cases(a_bank(rng), 800, rng) for _ in range(9)]
    k = len(old[0][0][0])
    flat = np.eye(k) * 0.5
    W = np.array([fit(X[:400], y[:400], np.zeros(k), flat)[0] for X, y, _ in old])
    new = a_bank(rng)
    Xs, ys, _ = cases(new, 400, rng)
    Xt, yt, it = cases(new, 400, rng)
    allX, ally = np.vstack([o[0][:400] for o in old]), np.concatenate([o[1][:400] for o in old])
    pooled = fit(allX, ally, np.zeros(k), flat)[0]
    out, shown = {"copy": float(((Xt @ pooled > 0) != yt).mean()), "act": [], "wrong": [], "alone": []}, []
    for n in SEEN:
        wrong, acted = np.zeros(len(CUTS)), np.zeros(len(CUTS))
        for j in range(9):                                                                     # pretend bank j is the new one
            m, P = belief(np.delete(W, j, 0))
            b, V = fit(old[j][0][:n], old[j][1][:n], m, P) if n else (m, np.linalg.inv(P))
            p = chance(old[j][0][400:], b, V)
            conf, bad = np.maximum(p, 1 - p), (p > 0.5) != old[j][1][400:]
            go = conf[:, None] >= CUTS
            wrong += (go & bad[:, None]).sum(0)
            acted += go.sum(0)
        rate = np.where(acted > 0, wrong / np.maximum(acted, 1), 0)
        cut = CUTS[np.flatnonzero(rate <= 0.9 * LIMIT)[0]]
        m, P = belief(W)
        b, V = fit(Xs[:n], ys[:n], m, P) if n else (m, np.linalg.inv(P))
        p = chance(Xt, b, V)
        go, bad = np.maximum(p, 1 - p) >= cut, (p > 0.5) != yt
        out["act"].append(float(go.mean()))
        out["wrong"].append(float(bad[go].mean()) if go.any() else 0.0)
        a = fit(Xs[:n], ys[:n], np.zeros(k), flat)[0] if n else np.r_[1.0, np.zeros(k - 1)]
        out["alone"].append(float(((Xt @ a > 0) != yt).mean()))
        if keep:
            shown.append("".join("p" if not g else "x" if w else "o" for g, w in zip(go[:200], bad[:200])))
    if keep:
        out["cells"], out["copy_cells"] = shown, "".join("x" if w else "o" for w in ((Xt @ pooled > 0) != yt)[:200])
    return out


if __name__ == "__main__":
    lo, hi = (int(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (1000, 1300)
    r = [world(s) for s in range(lo, hi)]
    act, wrong = np.array([x["act"] for x in r]), np.array([x["wrong"] for x in r])
    tot = (act * wrong).sum(0) / act.sum(0)
    res = {"seen": SEEN, "act": act.mean(0).round(3).tolist(), "wrong": tot.round(3).tolist(), "over": (wrong > 0.08).mean(0).round(3).tolist(), "copy": round(float(np.mean([x["copy"] for x in r])), 3), "copy_over": round(float(np.mean([x["copy"] > 0.08 for x in r])), 3),
           "alone": np.array([x["alone"] for x in r]).mean(0).round(3).tolist(), "worlds": len(r)}
    print(res)
    if lo >= 1000:
        json.dump(res, open("outputs/ask.json", "w"))
