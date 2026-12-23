"""Stage 6: forecast next month's realised variance, and with it the premium.

Usage
  python forecast.py
      Reads data/clean/premium.csv and writes data/clean/forecasts.csv and
      results/har_coefficients.csv.

Every forecast is made on day t for realised variance over days t+1 to t+21. Both
are in annualised variance (0.04 means 20% vol). The forecast premium is iv^2 minus
the forecast, so a better variance forecast is a better premium forecast.

Models
  naive        last month's realised variance carries on
  implied      the option market's own number, iv^2 (assumes no premium)
  har          HAR of Corsi (2009): yesterday, last week and last month of realised variance
  har_iv       HAR plus implied variance
  har_iv_down  HAR plus implied variance plus last month's downside variance (falling days only),
               the stress-aware model (Patton and Sheppard 2015)

Out of sample, no look-ahead
  long layer    expanding window. Refit every 21 days using only rows whose 21-day outcome
                was already known on the refit day. First forecast after 3 years of training.
  recent layer  models fitted on the whole long layer (which ends in 2021) and applied to
                2025-26 unchanged. Your own iv30 matches VHSI, so the coefficients carry over.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from vol_tools import DAYS_PER_YEAR, WINDOW, hac_ols

CLEAN_DIR = Path("data/clean")
RESULTS_DIR = Path("results")
MIN_TRAIN = 756          # three years of daily rows before the first long-layer forecast
MIN_TRAIN_RECENT = 126   # only used if the long layer is missing
REFIT_EVERY = WINDOW

MODELS = {
    "naive": None,
    "implied": None,
    "har": ["rv_d", "rv_w", "rv_m"],
    "har_iv": ["rv_d", "rv_w", "rv_m", "iv2"],
    "har_iv_down": ["rv_d", "rv_w", "rv_m", "down_m", "iv2"],
}


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Everything here is known at the close on day t."""
    d = d.sort_values("date").reset_index(drop=True).copy()
    sq = d["ret"] ** 2
    d["y"] = (d["rv_fwd"] / 100) ** 2
    d["iv2"] = (d["iv"] / 100) ** 2
    d["rv_d"] = DAYS_PER_YEAR * sq
    d["rv_w"] = DAYS_PER_YEAR * sq.rolling(5).mean()
    d["rv_m"] = (d["rv_past"] / 100) ** 2
    d["down_m"] = DAYS_PER_YEAR * (sq * (d["ret"] < 0)).rolling(WINDOW).mean()
    return d


def fit(train: pd.DataFrame, cols: list[str]) -> np.ndarray:

    # learn the weights on the training data

    # base the inputs and the model based off the definitions provided in the information above please

    # the weight on last month's volatility in HAR will usually differ from its weight in HAR + implied where the work is distributed

    X = np.column_stack([np.ones(len(train)), train[cols].to_numpy(float)])
    return np.linalg.lstsq(X, train["y"].to_numpy(float), rcond=None)[0]

def predict(rows: pd.DataFrame, cols: list[str], beta: np.ndarray, floor: float) -> np.ndarray:

    # take the rule from fit and apply it to the new days to generate the forecast

    X = np.column_stack([np.ones(len(rows)), rows[cols].to_numpy(float)])
    return np.maximum(X @ beta, floor)   # a variance forecast can't go below zero


def simple_forecasts(d: pd.DataFrame) -> pd.DataFrame:
    d["f_naive"] = d["rv_m"]
    d["f_implied"] = d["iv2"]
    return d


def expanding_forecasts(d: pd.DataFrame, min_train: int) -> pd.DataFrame:

    """Refit every REFIT_EVERY rows on data whose outcome is known by the refit day."""

    # I do not want to use a d["f_har"] = predict(d, cols, beta, floor) where beta is fitted on the whole sample because that would be look-ahead. Instead, I want to move through the time series one month at a time, refitting the model only on rows whose outcome was known by that day.

    # make the forecasts for the 2001 and 2021 history - move through the time one month at a time to reflect the past data

    d = simple_forecasts(d)
    # vaive and implied are already filled in, so only fit the HAR models

    all_cols = sorted({c for cols in MODELS.values() if cols for c in cols})
    usable = d[all_cols + ["y"]].notna().all(axis=1).to_numpy()

    for name, cols in MODELS.items():

        if cols is None:
            continue

        d[f"f_{name}"] = np.nan
        start = None
        for i in range(len(d)):
            known = usable[: max(i - WINDOW + 1, 0)]      # rows j <= i-21 have a known outcome
            if known.sum() >= min_train:
                start = i
                break

        if start is None:
            continue

        for i in range(start, len(d), REFIT_EVERY):
            train = d.iloc[: i - WINDOW + 1][usable[: i - WINDOW + 1]] # move to days up to i-21 only so that we only test the outcomes whcih we are certain have occure

            # remaining block of code ensures that we only refit this monthly rather than daily  - practically provides the same result
            beta = fit(train, cols)
            block = d.iloc[i: i + REFIT_EVERY]
            ok = block[cols].notna().all(axis=1)
            idx = block.index[ok]
            d.loc[idx, f"f_{name}"] = predict(d.loc[idx], cols, beta, 0.5 * train["y"].min())
    
    return d


def transfer_forecasts(recent: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Fit on the long layer, forecast the recent layer to model the 2025-26 period. The recent layer is not used for training, so no look-ahead."""
    recent = simple_forecasts(recent)
    for name, cols in MODELS.items():
        if cols is None:
            continue
        train = long.dropna(subset=cols + ["y"])
        beta = fit(train, cols) # Every one of those outcomes was finished by mid-2021 so not look ahead bias
        recent[f"f_{name}"] = np.nan
        ok = recent[cols].notna().all(axis=1)
        recent.loc[ok, f"f_{name}"] = predict(recent[ok], cols, beta, 0.5 * train["y"].min())
    return recent


def coefficient_table(d: pd.DataFrame) -> pd.DataFrame:
    """Full-sample fit with Newey-West t-stats, for the thesis table."""

     # Fit each model once on the whole long layer and report how much weight each input get
     # whether that weight is reliably different from zero
    rows = []
    for name, cols in MODELS.items():
        if cols is None:
            continue
        x = d.dropna(subset=cols + ["y"])
        res = hac_ols(x["y"], np.column_stack([np.ones(len(x)), x[cols]]))
        for term, b, t in zip(["const"] + cols, res["params"], res["t"]):
            rows.append({"layer": d["layer"].iloc[0], "model": name, "term": term,
                         "coef": b, "t_nw": t, "r2": res["r2"], "n": res["n"]})
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    prem = pd.read_csv(CLEAN_DIR / "premium.csv", parse_dates=["date"])
    layers = {name: features(g) for name, g in prem.groupby("layer")}

    out, coefs = [], []
    if "long" in layers:
        long = layers["long"]
        out.append(expanding_forecasts(long.copy(), MIN_TRAIN))
        coefs.append(coefficient_table(long))
        if "recent" in layers:
            out.append(transfer_forecasts(layers["recent"].copy(), long))
    elif "recent" in layers:
        print("No long layer, so the recent layer is forecast with its own expanding window.")
        print("That leaves only a few months out of sample. Treat the results as illustrative.")
        out.append(expanding_forecasts(layers["recent"].copy(), MIN_TRAIN_RECENT))

    fc = pd.concat(out, ignore_index=True)
    fcols = [f"f_{m}" for m in MODELS]
    for m in MODELS:
        fc[f"vrp_hat_{m}"] = fc["iv2"] - fc[f"f_{m}"]
    keep = ["date", "layer", "regime", "iv", "iv2", "rv_m", "y"] + fcols + [f"vrp_hat_{m}" for m in MODELS]
    fc[keep].to_csv(CLEAN_DIR / "forecasts.csv", index=False, float_format="%.8f")

    if coefs:
        coef = pd.concat(coefs, ignore_index=True)
        coef.to_csv(RESULTS_DIR / "har_coefficients.csv", index=False, float_format="%.4f")
        print("Full-sample coefficients, long layer (Newey-West t-stats)")
        print(coef.pivot_table(index="term", columns="model", values="coef").round(3).to_string())
        print(coef.pivot_table(index="term", columns="model", values="t_nw").round(1)
              .add_prefix("t_").to_string())

    print("\nOut-of-sample forecasts")
    for layer, g in fc.groupby("layer"):
        g = g.dropna(subset=fcols + ["y"])
        print(f"  {layer}: {len(g):,} days with every model and a known outcome, "
              f"{g['date'].min().date()} to {g['date'].max().date()}")
    print(f"Saved {CLEAN_DIR / 'forecasts.csv'}")


if __name__ == "__main__":
    main()


# HAR with a downside risk is considered as a stress aware model since a period of risk settles longer (known as the leverage effect)

