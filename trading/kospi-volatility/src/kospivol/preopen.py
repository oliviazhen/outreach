"""Kospi pre-open sheet: what the overnight US session means for today's Kospi open.

Each Korean trading day, before the 9 am Seoul open, the sheet takes what happened
overnight and outputs:

    1. expected gap       where KOSPI 200 should open versus yesterday's close
    2. expected move      today's expected move (close to close), as a multiple of the
                          one-day move VKOSPI priced at yesterday's close
    3. vol adjustment     how many vol points the overnight news adds to the usual
                          forecast, with a flag: normal / caution / alert

Inputs, all known before 9 am Seoul:
    dsp    overnight S&P 500 return (log)
    dvix   overnight change in VIX (log)
    dfx    overnight change in USD/KRW (log; the quote closes in New York time)
plus Kospi's own recent volatility and yesterday's VKOSPI.

"Overnight" = from the last close known at yesterday's Korean close to the last close
before today's Korean open. US closes happen at 5-6 am Seoul, so both ends are known in
time. If Korea is shut for a holiday, the moves add up across every session missed.

Everything is walk-forward: on each day the models use only days whose answer was known,
and are refitted every 21 days, as in forecast.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import ANNUAL

FLOOR = 1.0                     # vol points squared, keeps logs defined on a flat day
OVERNIGHT = ["dsp", "dvix", "dfx"]
HAR = ["rv_d", "rv_w", "rv_m", "iv"]
CAUTION, ALERT = 0.90, 0.97     # flag cut-offs: top 10% and top 3% of past adjustments


# ---------- data ----------

def _read(path: Path) -> pd.Series:
    d = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
    return d["Price"].sort_index()


def load_kospi_ohlc(raw_dir: Path) -> pd.DataFrame:
    k = pd.read_csv(raw_dir / "kospi200_2003_2026.csv", parse_dates=["Date"]).set_index("Date")
    return k[["Open", "Price"]].rename(columns={"Open": "open", "Price": "close"}).sort_index()


def overnight_moves(kr_days: pd.DatetimeIndex, prices: dict[str, pd.Series]) -> pd.DataFrame:
    """For each Korean day t: the move in each US/FX price between Korean close t and open t+1.

    Last close known at Korean close t   = last quote dated before day t (it closed ~6 am day t)
    Last close known at Korean open t+1  = last quote dated before day t+1
    """
    nxt = pd.Series(kr_days[1:], index=kr_days[:-1])
    out = pd.DataFrame(index=kr_days[:-1])
    for name, p in prices.items():
        lp = np.log(p)
        before_today = lp.reindex(lp.index.union(kr_days)).ffill().shift(1).reindex(kr_days[:-1])
        before_next = lp.reindex(lp.index.union(nxt.values)).ffill().shift(1).reindex(nxt.values)
        out[name] = before_next.values - before_today.values
    return out


def build(d: pd.DataFrame, raw_dir: Path) -> pd.DataFrame:
    """One row per Korean day t: inputs known before open t+1, and what then happened on t+1."""
    ohlc = load_kospi_ohlc(raw_dir).reindex(d.index)
    prices = {"dsp": _read(raw_dir / "sp500_2013_2026.csv"),
              "dvix": _read(raw_dir / "vix_2013_2026.csv"),
              "dfx": _read(raw_dir / "usdkrw_2013_2026.csv")}
    x = d[HAR + ["ret"]].copy()
    x = x.join(overnight_moves(d.index, prices))
    nxt_open = ohlc["open"].shift(-1)
    x["gap"] = 100 * np.log(nxt_open / ohlc["close"])            # % gap at the next open
    x["next_ret"] = x["ret"].shift(-1)
    x["next_var"] = 1e4 * x["next_ret"] ** 2 * ANNUAL              # next day, annualised vol pts^2
    x["implied_move"] = x["iv"] / np.sqrt(ANNUAL)                  # VKOSPI's one-day sd, %
    return x.dropna(subset=OVERNIGHT + ["gap", "next_ret"] + HAR)


# ---------- models ----------

def _var_features(x: pd.DataFrame, with_overnight: bool) -> pd.DataFrame:
    """Log variances for the HAR part; overnight moves as absolute size (and VIX signed)."""
    f = np.log((x[HAR] ** 2).clip(lower=FLOOR))
    if with_overnight:
        f = f.assign(abs_sp=100 * x["dsp"].abs(), dvix=x["dvix"], abs_fx=100 * x["dfx"].abs())
    return f


def walk_forward(x: pd.DataFrame, first_train: int = 756, refit_every: int = 21) -> pd.DataFrame:
    """Daily pre-open sheets, each built only from days already known."""
    y_gap = x["gap"]
    y_var = np.log(x["next_var"].clip(lower=FLOOR))
    Xg = sm.add_constant(100 * x[OVERNIGHT])
    Xb, Xo = sm.add_constant(_var_features(x, False)), sm.add_constant(_var_features(x, True))
    rows, fit = [], {}
    for i in range(first_train, len(x)):
        if (i - first_train) % refit_every == 0:
            tr = slice(0, i)                       # day j's answer is known at day j+1 open <= day i
            g = sm.OLS(y_gap.iloc[tr], Xg.iloc[tr]).fit()
            b = sm.OLS(y_var.iloc[tr], Xb.iloc[tr]).fit()
            o = sm.OLS(y_var.iloc[tr], Xo.iloc[tr]).fit()
            # flag cut-offs from the training days' own adjustments
            adj_tr = _adj(b, o, Xb.iloc[tr], Xo.iloc[tr])
            fit = {"g": g, "b": b, "o": o,
                   "caution": adj_tr.quantile(CAUTION), "alert": adj_tr.quantile(ALERT)}
        row = x.iloc[i]
        exp_gap = float(fit["g"].predict(Xg.iloc[[i]]).iloc[0])
        vol_o = _vol(fit["o"], Xo.iloc[[i]])
        adj = float(_adj(fit["b"], fit["o"], Xb.iloc[[i]], Xo.iloc[[i]]).iloc[0])
        flag = "alert" if adj >= fit["alert"] else "caution" if adj >= fit["caution"] else "normal"
        rows.append({"date": x.index[i], "exp_gap": exp_gap, "gap": row["gap"],
                     "exp_move_x": vol_o / row["iv"],
                     "actual_move_x": abs(row["next_ret"]) * 100 / row["implied_move"] / np.sqrt(2 / np.pi),
                     "vol_adj": adj, "flag": flag, "iv": row["iv"], "next_ret": row["next_ret"],
                     **{k: row[k] for k in OVERNIGHT}})
    return pd.DataFrame(rows).set_index("date")


def _corr(res) -> float:
    """Mean correction for a log-variance fit (Duan's smearing estimator).

    forecast.py adds s^2 / 2, which assumes normal errors in logs. That is fine for monthly
    variance, but one day's squared return is far from normal in logs, and s^2 / 2 roughly
    doubles the forecast variance. Smearing uses the average of exp(error) instead.
    """
    return float(np.log(np.mean(np.exp(res.resid))))


def _vol(res, X) -> float:
    """Forecast vol (vol points) from a log-variance fit, mean-corrected by smearing."""
    return float(np.sqrt(np.exp(res.predict(X).iloc[0] + _corr(res))))


def _adj(b, o, Xb, Xo) -> pd.Series:
    """Vol points the overnight inputs add to the usual (history + VKOSPI) forecast."""
    vb = np.sqrt(np.exp(b.predict(Xb) + _corr(b)))
    vo = np.sqrt(np.exp(o.predict(Xo) + _corr(o)))
    return pd.Series(np.asarray(vo - vb), index=Xb.index)


# ---------- backtest ----------

def gamma_pnl(s: pd.DataFrame) -> pd.Series:
    """Daily P&L of a short at-the-money option position hedged each day, in vol points.

    Earns the variance VKOSPI priced for the day, pays the variance that happened:
        (iv^2 / 252 - (100 r)^2) / (2 iv)      (the daily version of the variance swap profit)
    """
    return (s["iv"] ** 2 / ANNUAL - (100 * s["next_ret"]) ** 2) / (2 * s["iv"])


def backtest(s: pd.DataFrame, surprise_top: float = 0.05) -> dict:
    """How well the flags picked out surprise days, against a simple VIX rule."""
    big = s["actual_move_x"] >= s["actual_move_x"].quantile(1 - surprise_top)   # moved far beyond VKOSPI
    pnl = gamma_pnl(s)
    losses = pnl.clip(upper=0)
    vix_rule = s["dvix"] >= np.log(1.14)                                       # the earlier 14% rule
    out = {"days": int(len(s)), "surprise_days": int(big.sum()),
           "gap_corr": float(s["exp_gap"].corr(s["gap"])),
           "gap_r2": float(s["exp_gap"].corr(s["gap"]) ** 2),
           "gap_sign_hit": float((np.sign(s["exp_gap"]) == np.sign(s["gap"]))[s["gap"].abs() > 0.5].mean())}
    for name, f in [("alert", s["flag"].eq("alert")),
                    ("caution_or_alert", s["flag"].isin(["caution", "alert"])),
                    ("vix_rule", vix_rule)]:
        out[name] = {"flagged": int(f.sum()), "share_of_days": float(f.mean()),
                     "capture": float(f[big].mean()), "precision": float(big[f].mean()) if f.any() else np.nan,
                     "share_of_gamma_losses": float(losses[f].sum() / losses.sum()),
                     "avg_move_x": float(s.loc[f, "actual_move_x"].mean())}
    out["normal_avg_move_x"] = float(s.loc[s["flag"].eq("normal"), "actual_move_x"].mean())
    return out


def sheet_for(fit_x: pd.DataFrame, dsp: float, dvix: float, dfx: float, today: pd.Timestamp | None = None) -> dict:
    """Live use: fit on all known days, then produce the sheet for given overnight moves (in %)."""
    x = fit_x
    g = sm.OLS(x["gap"], sm.add_constant(100 * x[OVERNIGHT])).fit()
    y = np.log(x["next_var"].clip(lower=FLOOR))
    b = sm.OLS(y, sm.add_constant(_var_features(x, False))).fit()
    o = sm.OLS(y, sm.add_constant(_var_features(x, True))).fit()
    last = x.iloc[[-1]].copy() if today is None else x.loc[[today]].copy()
    last[OVERNIGHT] = [[dsp / 100, dvix / 100, dfx / 100]]
    Xg = sm.add_constant(100 * last[OVERNIGHT], has_constant="add")
    Xb = sm.add_constant(_var_features(last, False), has_constant="add")
    Xo = sm.add_constant(_var_features(last, True), has_constant="add")
    adj_all = _adj(b, o, sm.add_constant(_var_features(x, False)), sm.add_constant(_var_features(x, True)))
    adj = float(_adj(b, o, Xb, Xo).iloc[0])
    return {"exp_gap": float(g.predict(Xg).iloc[0]), "exp_move_x": _vol(o, Xo) / float(last["iv"].iloc[0]),
            "vol_adj": adj, "flag": "alert" if adj >= adj_all.quantile(ALERT) else
            "caution" if adj >= adj_all.quantile(CAUTION) else "normal",
            "gap_coefs": g.params.to_dict(), "var_coefs": o.params.to_dict()}
