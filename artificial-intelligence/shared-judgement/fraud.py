"""Problem 3: small banks see too little fraud to learn from.   python fraud.py

Simulated payments. Six kinds of scam exist, and each bank has only met two of them. Then all six reach every bank.
  Alone:        each bank trains on its own payments.
  Together:     federated averaging. Banks train on their own payments and share only what the model learned, never the payments.
  Both:         each bank keeps its own model beside the shared one.
  One big pile: every payment in one place. Not something banks could do, but it shows the best possible.
Each check may send 1% of payments to a person.
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

BANKS, KINDS, D, N, FRAUDS, HID = 10, 6, 10, 6000, 30, 16


def scams(rng):
    out = []
    for _ in range(KINDS):
        c = rng.choice(D, 3, replace=False)
        out.append((c, rng.choice([-1, 1], 3) * rng.uniform(1.8, 2.8, 3)))
    return out


def payments(rng, S, kinds, n, frauds, shift):
    X = rng.normal(0, 1, (n, D)) + shift
    y, k = np.zeros(n), np.full(n, -1)
    i = rng.choice(n, frauds, replace=False)
    k[i] = rng.choice(kinds, frauds)
    for r in i:
        c, m = S[k[r]]
        X[r, c] += m
    y[i] = 1
    return X, y, k


def start(rng):
    return [rng.normal(0, 0.35, (D, HID)), np.zeros(HID), rng.normal(0, 0.35, HID), np.zeros(1)]


def forward(w, X):
    h = np.tanh(X @ w[0] + w[1])
    return h, h @ w[2] + w[3][0]


def train(w, X, y, rng, steps: int, lr: float = 0.12):
    """A small neural network. Fraud is rare, so each batch is half fraud."""
    w, f, g = [a.copy() for a in w], np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(steps):
        i = np.r_[rng.choice(f, 32), rng.choice(g, 32)]
        x = X[i] + rng.normal(0, 0.25, (64, D))
        h, z = forward(w, x)
        e = (1 / (1 + np.exp(-z)) - y[i]) / 64
        back = np.outer(e, w[2]) * (1 - h ** 2)
        for a, d in zip(w, (x.T @ back + 1e-3 * w[0], back.sum(0), h.T @ e + 1e-3 * w[2], np.array([e.sum()]))):
            a -= lr * d * 4
    return w


def place(z):
    return z.argsort().argsort() / len(z)


def found(w, X, y, k, own=None) -> np.ndarray:
    """Share of each kind of scam caught when 1% of payments go to a person. With own: a payment is ranked by whichever model is more worried."""
    z = forward(w, X)[1]
    if own is not None:
        z = np.maximum(place(z), place(forward(own, X)[1]))
    hit = z >= np.quantile(z, 0.99)
    return np.array([hit[k == j].mean() for j in range(KINDS)])


def world(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    S, shift = scams(rng), rng.normal(0, 0.25, (BANKS, D))
    seen = [sorted(rng.choice(KINDS, 2, replace=False).tolist()) for _ in range(BANKS)]
    for j in range(KINDS):                                                                       # every kind has been met somewhere
        if not any(j in s for s in seen):
            seen[j][0] = j
    data = [payments(rng, S, s, N, FRAUDS, sh) for s, sh in zip(seen, shift)]
    test = [payments(rng, S, list(range(KINDS)), 20000, 180, sh) for sh in shift]
    w0 = start(rng)
    alone = [train(w0, X, y, rng, 1500) for X, y, _ in data]
    w = w0
    for _ in range(60):
        parts = [train(w, X, y, rng, 25) for X, y, _ in data]
        w = [np.mean([p[a] for p in parts], 0) for a in range(4)]
    big = train(w0, np.vstack([d[0] for d in data]), np.concatenate([d[1] for d in data]), rng, 3000)
    f = lambda m: np.array([found(m[b] if isinstance(m[0], list) else m, *test[b]) for b in range(BANKS)])
    return {"alone": f(alone), "together": f(w), "both": np.array([found(w, *test[b], own=alone[b]) for b in range(BANKS)]), "big": f(big), "seen": seen}


if __name__ == "__main__":
    lo, hi = (int(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (1000, 1060)
    with Pool(2) as p:
        r = p.map(world, range(lo, hi))
    met = np.array([[[j in s for j in range(KINDS)] for s in x["seen"]] for x in r])
    res = {"worlds": len(r)}
    for m in ("alone", "together", "both", "big"):
        a = np.array([x[m] for x in r])
        res[m] = {"all": round(float(a.mean()), 3), "met": round(float(a[met].mean()), 3), "new": round(float(a[~met].mean()), 3)}
    print(res)
    if lo >= 1000:
        json.dump(res, open("outputs/fraud.json", "w"))
