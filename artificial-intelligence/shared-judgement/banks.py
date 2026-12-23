"""Ten practice banks on one platform.

How people decide is learned from 1,989 real mortgage applications (Boston, 1990). Each practice bank then gets its own version:
a little stricter or looser, and weighing things a little differently. How much banks differ is my assumption (SPREAD, SHIFT).
"""
import numpy as np
import pandas as pd

FEATURES = {"obrat": "debts", "loanprc": "size of loan against price", "chist": "clean record", "pubrec": "past bankruptcy", "unver": "details not verified", "self": "self employed", "hrat": "housing cost", "cosign": "co-signer"}
SPREAD, SHIFT = 0.35, 0.7


def real() -> tuple:
    import wooldridge
    d = wooldridge.data("loanapp").dropna(subset=list(FEATURES) + ["approve"])
    x = d[list(FEATURES)].astype(float).copy()
    x["loanprc"], x["obrat"], x["hrat"] = x["loanprc"].clip(upper=1.2), x["obrat"].clip(upper=70), x["hrat"].clip(upper=50)
    return x, d["approve"].to_numpy(float)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, y, mean, precision, steps: int = 12) -> tuple:
    """Logistic regression pulled towards what we already believed (mean, precision). Returns the weights and how unsure we are."""
    b = mean.copy()
    for _ in range(steps):
        p = sigmoid(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + precision
        d = np.linalg.solve(H, X.T @ (y - p) - precision @ (b - mean))
        b = b + d
        if np.abs(d).max() < 1e-6:
            break
    p = sigmoid(X @ b)
    return b, np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + precision)


RAW, Y = real()
MU, SD = RAW.mean().to_numpy(), RAW.std().to_numpy()
Z = np.column_stack([np.ones(len(RAW)), (RAW.to_numpy() - MU) / SD])
BASE, _ = fit(Z, Y, np.zeros(Z.shape[1]), np.eye(Z.shape[1]) * 0.1)


def a_bank(rng) -> np.ndarray:
    return BASE + np.r_[rng.normal(0, SHIFT), rng.normal(0, SPREAD, len(BASE) - 1)]


def cases(bank, n: int, rng) -> tuple:
    """Applications drawn from the real ones, decided by people at this bank."""
    i = rng.integers(0, len(Z), n)
    return Z[i], (rng.random(n) < sigmoid(Z[i] @ bank)).astype(float), i
