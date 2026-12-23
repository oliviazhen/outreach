"""Stage 5: does each version of the Index track Shift's own ABS comparison series?

Compares the published Index, the calendar-adjusted Index and the model trend
against the two series Shift shows on its methodology page. Correlation at lag k
pairs the Index in month t with the ABS series in month t+k (k > 0: Index leads).
Spending is a 6-month rate, so the Index is also tested after a matching
6-month average.
"""
import numpy as np
import pandas as pd

from . import config as C

ABS_SERIES = {"hsi_discretionary": "abs_hsi_discretionary_6m_saar",
              "hours_worked": "abs_hours_worked_3m_saar"}


def lag_corr(x: pd.Series, y: pd.Series, max_lag: int = C.ABS_MAX_LAG) -> pd.Series:
    out = {}
    for k in range(-max_lag, max_lag + 1):
        d = pd.concat([x, y.shift(-k)], axis=1, sort=False).dropna()
        out[k] = d.iloc[:, 0].corr(d.iloc[:, 1]) if len(d) > 10 else np.nan
    return pd.Series(out, name="corr")


def run(raw: pd.DataFrame, adjusted: pd.DataFrame, trend: pd.Series, abs_: pd.DataFrame) -> dict:
    versions = {"published": raw["national"], "calendar_adjusted": adjusted["national"],
                "trend": trend}
    versions["calendar_adjusted_6m"] = adjusted["national"].rolling(6).mean()
    rows, summary = [], {}
    for abs_name, abs_col in ABS_SERIES.items():
        for period, start in (("full", None), ("post_covid", C.POST_COVID_START)):
            target = abs_[abs_col].loc[start:] if start else abs_[abs_col]
            for vname, series in versions.items():
                lc = lag_corr(series, target)
                for k, r in lc.items():
                    rows.append({"abs": abs_name, "period": period, "version": vname,
                                 "lag": k, "corr": round(r, 3)})
                best = lc.abs().idxmax()
                summary[f"{abs_name}|{period}|{vname}"] = {
                    "corr_lag0": round(lc[0], 3), "best_lag": int(best),
                    "corr_best": round(lc[best], 3)}
    pd.DataFrame(rows).to_csv(C.OUT / "abs_lag_correlations.csv", index=False)
    return summary
