"""
Step 4: predict how big the ASX day's move will be, compared with the ASX VIX.

Two models of the day's variance, both in logs:
    base       ASX's own recent volatility + yesterday's ASX VIX
    overnight  base + the size of last night's S&P move, the US VIX change
               and the size of the AUD/USD move
The difference between them (in vol points) is the "vol adjustment": how much
last night's news should add to the usual forecast. Mornings where it is in the
top 10% / top 3% of past adjustments are flagged "caution" / "alert".

Everything is walk-forward, as in step 3: refit every 21 trading days on an
expanding window, using only rows before the day being predicted.

Input  : data_clean/asx_overnight.csv (step 2)
Output : outputs/asx_magnitude.csv  one row per test day

Run from the project folder:  python 4_magnitude.py

# Confirm that this model works through the same process as in the direction but considers the variance instead (we measure the size of the prediction based on the actual, how strong this model is, and how it is scored is diffferent since we use QLIKE which assesses the accuracy of the model)
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
ANNUAL = 252
FIRST_TRAIN = 756
REFIT_EVERY = 21
FLOOR = 1.0                     # vol points squared: keeps log() defined on a flat day
CAUTION, ALERT = 0.90, 0.97     # flag cut-offs: top 10% and top 3% of past adjustments
HISTORY = ["rv_d", "rv_w", "rv_m", "iv"]


def load() -> pd.DataFrame:
    """Add the inputs known before the open, all in annualised vol points."""
    x = pd.read_csv(CLEAN / "asx_overnight.csv", parse_dates=["date"], index_col="date")
    r2 = (100 * x["ret"]) ** 2 * ANNUAL                     # each day's variance, vol pts^2
    past = r2.shift(1)                                       # only days BEFORE today
    x["rv_d"] = np.sqrt(past)                                # yesterday
    x["rv_w"] = np.sqrt(past.rolling(5).mean())              # last week
    x["rv_m"] = np.sqrt(past.rolling(22).mean())             # last month
    x["iv"] = x["vix"].shift(1)                              # yesterday's close: known at the open
    x["target_var"] = r2                                     # what we predict: today's variance
    x["implied_move"] = x["iv"] / np.sqrt(ANNUAL)            # the VIX's one-day move, %
    return x.dropna(subset=HISTORY)

    # Build the inputs known before the open from the three files listed


def features(x: pd.DataFrame, with_overnight: bool) -> np.ndarray:
    """Log variances for history and VIX; overnight moves as sizes (VIX change signed)."""
    f = np.log((x[HISTORY] ** 2).clip(lower=FLOOR))
    if with_overnight:
        f = f.assign(abs_sp=100 * x["dsp"].abs(),
                     dvix=100 * x["dvix"],
                     abs_aud=100 * x["daud"].abs())
    return np.column_stack([np.ones(len(f)), f.to_numpy()])


def fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Least squares, plus the smearing correction for going back from logs.

    exp(average of log variance) is below the average variance, so forecasts
    are scaled up by the average of exp(error) on the training days (Duan's
    smearing estimator; the s^2/2 shortcut overstates daily variance ~2x).
    """
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    smear = float(np.log(np.mean(np.exp(y - X @ b)))) # Scale the log term up using the average of the training errors
    return b, smear


def vol(X: np.ndarray, b: np.ndarray, smear: float) -> np.ndarray:
    """Forecast volatility in vol points. Converts the log forecast back to vol points, the units traders use, since log variance on its own is not that informative"""
    return np.sqrt(np.exp(X @ b + smear))


def walk_forward(x: pd.DataFrame) -> pd.DataFrame:
    Xb, Xo = features(x, False), features(x, True)
    y = np.log(x["target_var"].clip(lower=FLOOR)).to_numpy()
    n = len(x)
    vol_b, vol_o = np.full(n, np.nan), np.full(n, np.nan)
    caution, alert = np.full(n, np.nan), np.full(n, np.nan)
    for start in range(FIRST_TRAIN, n, REFIT_EVERY):
        bb, sb = fit(Xb[:start], y[:start])              # rows before `start` only
        bo, so = fit(Xo[:start], y[:start])
        adj_train = vol(Xo[:start], bo, so) - vol(Xb[:start], bb, sb)
        end = min(start + REFIT_EVERY, n)
        vol_b[start:end] = vol(Xb[start:end], bb, sb)
        vol_o[start:end] = vol(Xo[start:end], bo, so)
        caution[start:end] = np.quantile(adj_train, CAUTION)
        alert[start:end] = np.quantile(adj_train, ALERT)

    out = pd.DataFrame({"vol_base": vol_b, "vol_overnight": vol_o,
                        "caution_cut": caution, "alert_cut": alert}, index=x.index)
    out["vol_adj"] = out["vol_overnight"] - out["vol_base"]
    out["flag"] = np.where(out["vol_adj"] >= out["alert_cut"], "alert",
                  np.where(out["vol_adj"] >= out["caution_cut"], "caution", "normal"))
    out["iv"] = x["iv"]
    out["ret"] = x["ret"]
    out["target_var"] = x["target_var"]
    out["exp_move_x"] = out["vol_overnight"] / out["iv"]
    # |return| / VIX's one-day move, scaled so a move exactly as the VIX priced reads 1.0
    out["actual_move_x"] = (100 * x["ret"].abs()) / x["implied_move"] / np.sqrt(2 / np.pi)
    return out.dropna(subset=["vol_overnight"])


    # Same process as in magnitude but instead this models the variance instead of the return - this value is always positive


def qlike(var_forecast: pd.Series, var_actual: pd.Series) -> float:
    """Standard loss for variance forecasts: lower is better, robust to noisy targets."""
    a = var_actual.clip(lower=FLOOR)
    return float((a / var_forecast - np.log(a / var_forecast) - 1).mean())


def main() -> None:
    x = load()
    s = walk_forward(x)

    # Checks
    assert s.index[0] == x.index[FIRST_TRAIN], "first prediction should follow the 3-year window"
    assert (x["iv"] == x["vix"].shift(1)).loc[s.index].all(), "VIX input must be yesterday's close"

    q_vix = qlike(s["iv"] ** 2, s["target_var"])
    q_base = qlike(s["vol_base"] ** 2, s["target_var"])
    q_over = qlike(s["vol_overnight"] ** 2, s["target_var"])

    print(f"Test period: {s.index[0].date()} to {s.index[-1].date()} ({len(s)} days)\n")
    print("Forecast loss (QLIKE, lower is better)")
    print(f"  ASX VIX alone          {q_vix:.3f}")
    print(f"  History + VIX (base)   {q_base:.3f}")
    print(f"  Base + overnight       {q_over:.3f}   ({(q_over / q_base - 1):+.1%} vs base)\n")

    print("Calibration: average expected vs actual move (multiples of the VIX's move)")
    print(f"  expected {s['exp_move_x'].mean():.2f}x   actual {s['actual_move_x'].mean():.2f}x\n")

    by_flag = s.groupby("flag").agg(days=("flag", "size"),
                                    share=("flag", lambda f: len(f) / len(s)),
                                    expected_x=("exp_move_x", "mean"),
                                    actual_x=("actual_move_x", "mean"))
    print("By flag")
    print(by_flag.reindex(["normal", "caution", "alert"]).to_string(float_format=lambda v: f"{v:.2f}"))

    OUT.mkdir(exist_ok=True)
    s.to_csv(OUT / "asx_magnitude.csv")


if __name__ == "__main__":
    main()

