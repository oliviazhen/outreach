"""Stage 3: sampling error implied by Shift's formula.

Shift publishes how the Index is built but not how uncertain each reading is.
Because the Index is a count (the share of businesses growing minus the share
shrinking), I can derive that uncertainty from the formula itself:

Index (one month) = 50 + 50 * (p_grow - p_shrink)      [0-100 scale, 50 neutral]
Var(p_grow - p_shrink) = [p_grow + p_shrink - (p_grow - p_shrink)^2] / n
Published Index = average of the last 3 months, so
  Var(level)  = Var_m / 9 * (3 + 4*rho + 2*rho^2)
  Var(change) = Var_m / 9 * 2 * (1 - rho^3)   since I_t - I_{t-1} = (m_t - m_{t-3}) / 3

rho is the correlation between neighbouring months' readings (and rho^2 two
months apart). Shift's sample is largely the same businesses each month, so
rho is likely above the default of 0: treat the default bands as a lower bound.
"""
import numpy as np
import pandas as pd

from . import config as C


def monthly_var(index_value: float, n: float, p_flat: float = C.P_FLAT, deff: float = C.DEFF) -> float:
    """Sampling variance of one month's Index reading, in Index points squared."""
    # Recover the two shares the variance needs from the published reading.
    # The scale mapping (50 + net/2) is my inference from Shift's description.
    net = (index_value - 50) / 50                 # p_grow - p_shrink
    moving = 1 - p_flat                           # p_grow + p_shrink
    # 2500 = 50^2 rescales from shares to Index points. deff widens the
    # simple-random-sample variance for Shift's reweighting to the ABS mix.
    return 2500 * deff * (moving - net ** 2) / n


def published_se(index_value: float, n: float, rho: float = C.RHO, **kw) -> dict:
    # Translate one month's variance into the three errors a reader needs:
    # a single month, the published 3-month level, and a published monthly change.
    v = monthly_var(index_value, n, **kw)
    return {"se_month": np.sqrt(v),
            "se_level": np.sqrt(v / 9 * (3 + 4 * rho + 2 * rho ** 2)),
            "se_change": np.sqrt(v / 9 * 2 * (1 - rho ** 3))}


def min_n_to_detect(gap: float, index_value: float = 50, z: float = 1.96, **kw) -> float:
    """Smallest cell size for which a reading `gap` points from 50 is significant."""
    # SE scales with 1/sqrt(n), so solve z * SE(n=1) / sqrt(n) = gap for n.
    se_at_n1 = published_se(index_value, 1, **kw)["se_level"]
    return (z * se_at_n1 / gap) ** 2


def run(panel: pd.DataFrame) -> dict:
    # Error bands for the latest month of every series. Segment sample sizes
    # are not published, so each segment gets an assumed share of the national n.
    latest = panel.iloc[-1]
    rows = []
    for col in panel.columns:
        n = C.N_NATIONAL * (1.0 if col == "national" else C.CELL_SHARE[col])
        se = published_se(latest[col], n)
        # z-scores answer the two questions a reader asks: is this reading
        # really away from 50, and is this month's move bigger than noise?
        rows.append({"series": col, "assumed_n": round(n), "latest": latest[col],
                     **{k: round(v, 3) for k, v in se.items()},
                     "z_vs_50": round((latest[col] - 50) / se["se_level"], 2),
                     "latest_change": round(panel[col].diff().iloc[-1], 2),
                     "z_change": round(panel[col].diff().iloc[-1] / se["se_change"], 2)})
    table = pd.DataFrame(rows)
    table.to_csv(C.OUT / "sampling_error_latest.csv", index=False)

    # Sensitivity of the national SE to the assumptions that Shift hasn't published.
    # A grid rather than one guess shows how much each unknown moves the answer.
    sens = []
    for p_flat in (0.1, 0.2, 0.3):
        for deff in (1.0, 1.5, 2.0):
            for rho in (0.0, 0.3, 0.6):
                se = published_se(latest["national"], C.N_NATIONAL, rho=rho, p_flat=p_flat, deff=deff)
                sens.append({"p_flat": p_flat, "deff": deff, "rho": rho,
                             "se_level": round(se["se_level"], 3), "se_change": round(se["se_change"], 3)})
    pd.DataFrame(sens).to_csv(C.OUT / "sampling_error_sensitivity.csv", index=False)

    # Compare the formula's SE with the observed SD of monthly changes: if the
    # observed swings are much larger, sampling is not what moves the Index.
    nat = table.set_index("series").loc["national"]
    sens_df = pd.DataFrame(sens)
    return {"national_se_level": nat.se_level, "national_se_change": nat.se_change,
            "national_se_month": nat.se_month,
            "se_level_range": [sens_df.se_level.min(), sens_df.se_level.max()],
            "observed_sd_change": round(panel["national"].diff().std(), 2),
            "min_n_for_1pt_gap": round(min_n_to_detect(1.0)),
            "min_n_for_2pt_gap": round(min_n_to_detect(2.0))}