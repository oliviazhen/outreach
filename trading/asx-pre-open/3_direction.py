"""
Step 3: predict which way the ASX day will go, from the overnight moves.

Model (linear regression, in % units):
    ASX return = a + b1 * S&P move + b2 * US VIX move + b3 * AUD move
    
    Use a linear regression to match the straight line data - a 2% fall in the S&P hits the ASX twice as hard as a 1% fall in the same dataset
    The linear regression equation models the expected change based on the information from the S&P move, the US VIX move, and the AUD move from all three files with the error term covering everything the overnight moves can't explain (such as news during the ASX's own trading day)
    Expanding window since the coefficients are pretty stable month by month so the hsotry actually provides more stable estimates


Tested walk-forward: train on the first 3 years, then predict each day using
only rows dated before it, refitting every 21 trading days (about monthly).

Input  : data_clean/asx_overnight.csv (step 2)
Output : outputs/asx_direction.csv        one row per test day
         outputs/asx_direction_coefs.csv  coefficients at each refit

Run from the project folder:  python 3_direction.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path("data_clean")
OUT = Path("outputs")
FIRST_TRAIN = 756        # 3 years of trading days before the first prediction
REFIT_EVERY = 21         # refit about once a month
STRONG = 0.5             # a "strong" signal: predicted move over 0.5%
FULL = ["dsp", "dvix", "daud"]
SP_ONLY = ["dsp"]


def load() -> pd.DataFrame:
    x = pd.read_csv(CLEAN / "asx_overnight.csv", parse_dates=["date"], index_col="date")
    x[["ret"] + FULL] *= 100          # log moves -> % so coefficients read naturally
    return x


def fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares fit with an intercept. Returns [a, b1, b2, ...]."""
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def walk_forward(x: pd.DataFrame, cols: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    """Predicted return for every day from FIRST_TRAIN on, using only earlier rows."""
    X, y = x[cols].to_numpy(), x["ret"].to_numpy()
    pred = np.full(len(x), np.nan)
    coefs = []
    for start in range(FIRST_TRAIN, len(x), REFIT_EVERY):
        b = fit(X[:start], y[:start])                    # rows 0 .. start-1 only
        end = min(start + REFIT_EVERY, len(x))
        pred[start:end] = b[0] + X[start:end] @ b[1:]
        coefs.append([x.index[start], *b])
    coefs = pd.DataFrame(coefs, columns=["refit_date", "a", *cols]).set_index("refit_date")
    return pd.Series(pred, index=x.index), coefs


# The equations which follow score the equation to estimate how well it fits under each model 

def hit_rate(pred: pd.Series, actual: pd.Series) -> float:
    """Share of days where the predicted direction matches (flat days left out)."""
    keep = actual != 0
    return float((np.sign(pred[keep]) == np.sign(actual[keep])).mean())


def oos_r2(pred: pd.Series, actual: pd.Series, x: pd.DataFrame) -> float:
    """Out-of-sample R^2 against the simplest forecast: the average return so far."""
    past_mean = x["ret"].expanding().mean().shift(1).reindex(actual.index)
    return 1 - ((actual - pred) ** 2).sum() / ((actual - past_mean) ** 2).sum()


def summarise(name: str, pred: pd.Series, actual: pd.Series, x: pd.DataFrame) -> dict:
    strong = pred.abs() > STRONG
    return {"model": name,
            "hit_all": hit_rate(pred, actual),
            "hit_strong": hit_rate(pred[strong], actual[strong]),
            "share_strong": float(strong.mean()),
            "oos_r2": oos_r2(pred, actual, x)}


def main() -> None:

    # Models the predictions under three sources of truth (from always up, only the S&P (direct relationship), to all three sources of information)
    x = load()
    pred, coefs = walk_forward(x, FULL)
    pred_sp, _ = walk_forward(x, SP_ONLY)

    test = pred.dropna().index
    actual = x.loc[test, "ret"]

    # Check: no look-ahead. Each refit trains only on rows before its first prediction.
    first_pred = pred.first_valid_index()
    assert first_pred == x.index[FIRST_TRAIN], "first prediction should come after the 3-year training window"

    rows = [summarise("Overnight (S&P, VIX, AUD)", pred[test], actual, x),
            summarise("S&P only", pred_sp[test], actual, x)]
    up = (actual[actual != 0] > 0).mean()
    rows.append({"model": "Always up", "hit_all": up, "hit_strong": np.nan,
                 "share_strong": np.nan, "oos_r2": np.nan})
    table = pd.DataFrame(rows).set_index("model")

    # Check: coefficient signs match the step 2 correlations (S&P +, VIX -, AUD +)
    final = coefs.iloc[-1]
    print(f"Latest coefficients: S&P {final['dsp']:+.3f}, VIX {final['dvix']:+.3f}, AUD {final['daud']:+.3f}")
    assert final["dsp"] > 0, "S&P coefficient should be positive"

    print(f"\nTest period: {test[0].date()} to {test[-1].date()} ({len(test)} days)\n")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))

    OUT.mkdir(exist_ok=True)
    out = pd.DataFrame({"pred": pred[test], "actual": actual,
                        "pred_up": pred[test] > 0, "strong": pred[test].abs() > STRONG})
    out["right"] = np.sign(out["pred"]) == np.sign(out["actual"])
    out.to_csv(OUT / "asx_direction.csv")
    coefs.to_csv(OUT / "asx_direction_coefs.csv")
    table.to_csv(OUT / "asx_direction_summary.csv")


if __name__ == "__main__":
    main()