"""Compare price triggers (a market maker's proposal) with a volatility trigger.

Every trigger only uses information available the day before, so nothing looks ahead.
The proposed price triggers apply to futures settlement prices, which are not public. The forward
proxy here (a rolling average of daily spot prices) is a stand-in and should be described as one.
"""

import numpy as np
import pandas as pd

from . import config


def build_signals(daily: pd.DataFrame) -> pd.DataFrame:
    """Forward proxy, realised volatility and the trigger flags for each day."""
    out = pd.DataFrame(index=daily.index)
    out["forward_proxy"] = daily["max_avg"].rolling(config.FORWARD_PROXY_DAYS, min_periods=10).mean()
    out["realised_vol"] = daily["log_price"].diff().rolling(config.VOL_WINDOW_DAYS, min_periods=10).std()

    calib = out.loc[: config.CALIBRATION_END, "realised_vol"].dropna()
    if len(calib) < 100:
        # Not enough history before the calibration cut-off: fall back to the first third of the data.
        calib = out["realised_vol"].dropna().iloc[: max(len(out) // 3, 1)]
    vol_threshold = float(calib.quantile(config.VOL_QUANTILE))
    out.attrs["vol_threshold"] = vol_threshold

    prior_proxy = out["forward_proxy"].shift(1)
    prior_vol = out["realised_vol"].shift(1)
    for level in config.PRICE_TRIGGERS:
        out[f"price_{level}"] = prior_proxy > level
    out["volatility"] = prior_vol > vol_threshold
    out["combined"] = out[f"price_{config.PRICE_TRIGGERS[0]}"] | out["volatility"]
    return out


TRIGGERS = [f"price_{lvl}" for lvl in config.PRICE_TRIGGERS] + ["volatility", "combined"]


def score(signals: pd.DataFrame, stressed: pd.Series, eps: pd.DataFrame,
          start: str | None = None) -> pd.DataFrame:
    """Score each trigger on the test period (after the calibration cut-off by default).

    coverage_pct      share of stressed days on which the trigger was on
    warned_episodes   episodes where the trigger fired before the episode started
    median_lead_days  median days from first firing to the episode's peak
    false_alarm_pct   share of trigger-on days with no stress in the following days
    days_on_pct       share of all days spent in stress mode (the cost of quoting less)
    """
    start = pd.Timestamp(start or config.CALIBRATION_END) + pd.Timedelta(days=1)
    sig = signals.loc[start:]
    st = stressed.loc[start:]
    test_eps = eps[pd.to_datetime(eps["start"]) >= start] if len(eps) else eps

    future_stress = (
        st.astype(int)[::-1].rolling(config.FALSE_ALARM_HORIZON_DAYS + 1, min_periods=1).max()[::-1] > 0
    )

    rows = []
    for name in TRIGGERS:
        on = sig[name].fillna(False).astype(bool)
        leads, warned = [], 0
        for _, ep in test_eps.iterrows():
            s, p = pd.Timestamp(ep["start"]), pd.Timestamp(ep["peak_date"])
            window = on.loc[s - pd.Timedelta(days=config.LEAD_WINDOW_DAYS): p]
            fired = window[window]
            if len(fired):
                first = fired.index[0]
                leads.append((p - first).days)
                warned += int(first < s)
        rows.append({
            "trigger": name,
            "coverage_pct": 100 * on[st].mean() if st.any() else np.nan,
            "episodes": len(test_eps),
            "warned_episodes": warned,
            "median_lead_days": float(np.median(leads)) if leads else np.nan,
            "false_alarm_pct": 100 * (~future_stress[on]).mean() if on.any() else np.nan,
            "days_on_pct": 100 * on.mean(),
        })
    return pd.DataFrame(rows)
