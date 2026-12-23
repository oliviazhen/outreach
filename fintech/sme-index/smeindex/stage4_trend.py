"""Stage 4: separate the underlying trend from noise with a state-space model.

The Index is a 3-month average of monthly readings m_t. Model each month as
  m_t   = mu_t + e_t          e_t   ~ N(0, s2_noise)   noise (sampling + other)
  mu_t  = mu_{t-1} + eta_t    eta_t ~ N(0, s2_level)   underlying level (random walk)
  I_t   = (m_t + m_{t-1} + m_{t-2}) / 3                 what Shift publishes
The state vector carries the last three mu's and e's, so the rolling average is
modelled exactly instead of being treated as white noise.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.initialization import Initialization

from . import config as C
from .stage3_sampling import monthly_var


# State holds the last 3 levels and 3 noise terms so the 3-month average is exact
class RollingLocalLevel(MLEModel):
    param_names = ["sigma2.level", "sigma2.noise"]

    def __init__(self, endog, window: int = C.ROLL):
        w = window
        super().__init__(endog, k_states=2 * w, k_posdef=2)
        self.w = w
        self["design", 0, :] = 1.0 / w
        self["obs_cov", 0, 0] = 0.0                     # noise already sits in the state
        T = np.zeros((2 * w, 2 * w))
        T[0, 0] = 1.0                                   # mu_t = mu_{t-1} + eta
        for i in range(1, w):
            T[i, i - 1] = 1.0                           # shift mu lags
            T[w + i, w + i - 1] = 1.0                   # shift e lags
        self["transition"] = T
        R = np.zeros((2 * w, 2))
        R[0, 0] = 1.0
        R[w, 1] = 1.0
        self["selection"] = R
        init = Initialization(2 * w)
        init.set((0, w), "approximate_diffuse")        # starting level unknown
        init.set((w, 2 * w), "stationary")              # noise has a known spread
        self.ssm.initialization = init

    @property
    def start_params(self):
        # Rough start: most of the month-to-month variance is noise
        v = np.nanvar(np.diff(self.endog[:, 0]))
        return np.array([0.1 * v, 3.0 * v])

    # Squaring keeps both variances positive during the search
    def transform_params(self, unconstrained):
        return unconstrained ** 2

    def untransform_params(self, constrained):
        return constrained ** 0.5

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        self["state_cov", 0, 0] = params[0]
        self["state_cov", 1, 1] = params[1]


def fit(y: pd.Series, fixed_noise: float | None = None, fixed_level: float | None = None):
    mod = RollingLocalLevel(y.values)
    fixed = {}
    if fixed_noise is not None:
        fixed["sigma2.noise"] = fixed_noise
    if fixed_level is not None:
        fixed["sigma2.level"] = fixed_level
    if not fixed:
        return mod.fit(disp=False, maxiter=500)
    with mod.fix_params(fixed):
        return mod.fit(disp=False, maxiter=500)


def fit_segment(y: pd.Series, level_floor: float):
    """Partial pooling: a segment's trend can't be steadier than the national trend
    (the national Index is an average of segments). If the free estimate falls
    below the national level variance (often exactly 0 in 66 months), refit with
    the level variance fixed at the national value."""
    res = fit(y)
    if res.params[0] >= level_floor:
        return res, False
    return fit(y, fixed_level=level_floor), True


def trend_table(y: pd.Series, res) -> pd.DataFrame:
    """Smoothed underlying level, its SE, and whether each month's move is significant."""
    # Smoothed uses all months, filtered only uses months available at the time
    s = res.smoothed_state
    P = res.smoothed_state_cov
    mu, mu_prev = s[0], s[1]
    se = np.sqrt(P[0, 0])
    # Both levels are in the state, so their covariance gives the SE of the move
    se_diff = np.sqrt(np.maximum(P[0, 0] + P[1, 1] - 2 * P[0, 1], 1e-12))
    f = res.filtered_state
    fP = res.filtered_state_cov
    out = pd.DataFrame({
        "input": y.values, "trend": mu, "trend_se": se,
        "trend_lo95": mu - 1.96 * se, "trend_hi95": mu + 1.96 * se,
        "z_vs_50": (mu - 50) / se,
        "trend_change": mu - mu_prev, "z_change": (mu - mu_prev) / se_diff,
        "realtime_trend": f[0], "realtime_se": np.sqrt(fP[0, 0]),
    }, index=y.index)
    out["significant_move"] = out.z_change.abs() > 1.96
    out.iloc[0, out.columns.get_loc("trend_change")] = np.nan
    return out


def ljung_box_p(res, lags=(3, 6)) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    e = res.standardized_forecasts_error[0][C.ROLL:]   # skip the start-up months
    lb = acorr_ljungbox(e, lags=list(lags))
    return {f"lag{k}": round(float(p), 3) for k, p in zip(lags, lb.lb_pvalue)}


def change_variance_decomposition(raw: pd.Series, adjusted: pd.Series, se_change: float) -> dict:
    """Split the variance of published monthly changes into calendar, sampling and other.
    Model-free: uses only observed changes and the formula-based sampling SE."""
    v_raw, v_adj, v_samp = raw.diff().var(), adjusted.diff().var(), se_change ** 2
    return {"var_change_published": round(v_raw, 3),
            "var_change_calendar_adjusted": round(v_adj, 3),
            "var_change_sampling_assumed": round(v_samp, 3),
            "share_calendar": round((v_raw - v_adj) / v_raw, 3),
            "share_sampling": round(v_samp / v_raw, 3),
            "share_other": round(max(v_adj - v_samp, 0) / v_raw, 3)}


def run(raw: pd.DataFrame, adjusted: pd.DataFrame) -> dict:
    from .stage3_sampling import published_se
    samp_var = monthly_var(50, C.N_NATIONAL)
    res_raw = fit(raw["national"])                 # diagnostic only: fails residual checks
    res_adj = fit(adjusted["national"])              # TODO: random walk over-smooths, try AR(1)
    # LR test: is the noise just sampling error
    res_fix = fit(adjusted["national"], fixed_noise=samp_var)
    lr = 2 * (res_adj.llf - res_fix.llf)

    decomposition = change_variance_decomposition(
        raw["national"], adjusted["national"], published_se(50, C.N_NATIONAL)["se_change"])

    tables = {"national": trend_table(adjusted["national"], res_adj)}
    latest, floored = [], []
    for col in adjusted.columns:
        if col != "national":
            # Floor at the national trend variance, flagged in the output
            res_col, was_floored = fit_segment(adjusted[col], res_adj.params[0])
            tables[col] = trend_table(adjusted[col], res_col)
            if was_floored:
                floored.append(col)
        t = tables[col].iloc[-1]
        latest.append({"series": col, "published": round(raw[col].iloc[-1], 2),
                       "calendar_adjusted": round(t.input, 2),
                       "trend": round(t.trend, 2), "trend_se": round(t.trend_se, 2),
                       "z_vs_50": round(t.z_vs_50, 2), "trend_change": round(t.trend_change, 2),
                       "z_change": round(t.z_change, 2),
                       "level_variance_floored": col in floored})
    for name, t in tables.items():
        t.to_csv(C.PROCESSED / f"trend_{name}.csv")
    pd.DataFrame(latest).to_csv(C.OUT / "trend_latest_by_series.csv", index=False)

    nat = tables["national"]
    return {
        "params_adjusted": {"sigma2_level": round(res_adj.params[0], 3),
                            "sigma2_noise": round(res_adj.params[1], 3)},
        "signal_to_noise": round(res_adj.params[0] / res_adj.params[1], 3),
        "segments_level_variance_floored": floored,
        "lr_test_noise_equals_sampling": {"lr": round(lr, 2), "df": 1},
        "ljung_box_p_adjusted_model": ljung_box_p(res_adj),
        "ljung_box_p_raw_model": ljung_box_p(res_raw),
        "noise_decomposition": decomposition,
        "latest_national": {k: round(float(v), 2) for k, v in nat.iloc[-1].items()
                            if k != "significant_move"},
        "months_with_significant_move": int(nat.significant_move.sum()),
        "months_trend_sig_below_50": int((nat.z_vs_50 < -1.96).sum()),
        "months_trend_sig_above_50": int((nat.z_vs_50 > 1.96).sum()),
    }