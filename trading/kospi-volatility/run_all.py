"""Run the whole Kospi volatility pipeline and save every table the write-up uses.

    python run_all.py

Reads data_raw/, writes outputs/ (CSV tables and site_data.json for the web page).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from kospivol import backtest, data, evaluate, forecast, premium, regimes, preopen, vix  # noqa: E402

RAW = Path("data_raw")
OUT = Path("outputs")


def preopen_live(x: pd.DataFrame, d: pd.DataFrame) -> dict:
    """Full-sample pre-open models and today's state, so the page can run the sheet live."""
    import statsmodels.api as sm
    y = np.log(x["next_var"].clip(lower=preopen.FLOOR))
    g = sm.OLS(x["gap"], sm.add_constant(100 * x[preopen.OVERNIGHT])).fit()
    b = sm.OLS(y, sm.add_constant(preopen._var_features(x, False))).fit()
    o = sm.OLS(y, sm.add_constant(preopen._var_features(x, True))).fit()
    adj = preopen._adj(b, o, sm.add_constant(preopen._var_features(x, False)),
                       sm.add_constant(preopen._var_features(x, True)))
    last = d.iloc[-1]
    return {"date": str(d.index[-1].date()), "iv": float(last["iv"]),
            "logvar": {k: float(np.log(max(last[k] ** 2, preopen.FLOOR))) for k in preopen.HAR},
            "gap": g.params.to_dict(), "base": b.params.to_dict(), "over": o.params.to_dict(),
            "corr_base": preopen._corr(b), "corr_over": preopen._corr(o),
            "caution": float(adj.quantile(preopen.CAUTION)), "alert": float(adj.quantile(preopen.ALERT))}


def main() -> None:
    OUT.mkdir(exist_ok=True)

    # 1. data, premium, regimes, up/down
    d = premium.premium_table(data.load(RAW))
    reg = regimes.label_regimes(d)
    summ = premium.summarise(d)
    early, late = premium.summarise(d[:"2023"]), premium.summarise(d["2024":])
    years = premium.by_year(d)
    years["up_share"] = d.groupby(d.index.year)["up_share"].mean()
    reg_t = regimes.regime_table(d, reg)
    worst = d["vrp"] <= d["vrp"].quantile(0.10)
    updown = {
        "all_days": float(d["up_share"].mean()),
        "worst_days": float(d.loc[worst, "up_share"].mean()),
        "worst_days_pre2024": float(d.loc[worst & (d.index.year < 2024), "up_share"].mean()),
        "worst_days_2026": float(d.loc[worst & (d.index.year == 2026), "up_share"].mean()),
    }
    print("Premium:", {k: round(v, 3) if isinstance(v, float) else v for k, v in summ.items()})
    print(reg_t.round(2), "\n")

    # 2. forecasts and evaluation
    f = forecast.walk_forward(d)
    f.to_csv(OUT / "forecasts.csv")
    period = pd.Series(np.where(f.index.year < 2024, "2016-23", "2024-26"), index=f.index)
    score = pd.concat([evaluate.scorecard(f),
                       evaluate.scorecard(f, reg).reindex(regimes.LABELS),
                       evaluate.scorecard(f, period)])
    dm_har = evaluate.dm_table(f, "har")
    dm_iv = evaluate.dm_table(f, "implied")
    dm_iv_late = evaluate.dm_table(f, "implied", period.eq("2024-26"))
    coefs = forecast.final_coefficients(d)
    print(score.round(3), "\n")

    # 3. backtest (cost 1 vol point per trade; 0 and 3 for sensitivity)
    bt = {c: backtest.trades(f, cost=c) for c in (0, 1, 3)}
    bt_sum = {c: backtest.summary(t) for c, t in bt.items()}
    t1 = bt[0]
    bt_period = {lab: backtest.summary(t1[m]) for lab, m in
                 [("2016-23", t1.index.year < 2024), ("2024-26", t1.index.year >= 2024)]}
    print(bt_sum[0].round(2), "\n")

    # 4. early warning: overnight US VIX moves
    dv = vix.add_overnight_vix(data.load(RAW), vix.load_vix(RAW))
    vix_h = vix.horizon_table(dv)
    vix_j = vix.jump_days(dv)
    vix_h.to_csv(OUT / "vix_horizons.csv", index=False)
    print(vix_h.round(3), vix_j, "\n")

    # 5. pre-open sheet: walk-forward sheets, backtest, and the live model for the page
    x = preopen.build(data.load(RAW), RAW)
    sheets = preopen.walk_forward(x)
    sheets.to_csv(OUT / "preopen_sheets.csv")
    po_bt = preopen.backtest(sheets)
    po_live = preopen_live(x, data.load(RAW))
    print("Pre-open:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in po_bt.items()}, "\n")

    # save tables
    years.to_csv(OUT / "premium_by_year.csv")
    reg_t.to_csv(OUT / "premium_by_regime.csv")
    score.to_csv(OUT / "forecast_scorecard.csv")
    pd.concat([dm_har, dm_iv]).to_csv(OUT / "dm_tests.csv", index=False)
    coefs.to_csv(OUT / "coefficients.csv")
    bt[0].to_csv(OUT / "backtest_trades.csv")

    # data for the web page: monthly series keep the file small
    m = d[["iv", "rv_fwd", "vrp", "up_share"]].resample("ME").mean().dropna()
    site = {
        "summary": summ, "early": early, "late": late, "updown": updown,
        "years": years.reset_index(names="year").round(4).to_dict("records"),
        "regimes": reg_t.reset_index().round(4).to_dict("records"),
        "monthly": [{"date": i.strftime("%Y-%m"), **{k: round(float(v), 3) for k, v in r.items()}}
                    for i, r in m.iterrows()],
        "scorecard": score.reset_index(names="group").round(4).to_dict("records"),
        "dm_har": dm_har.round(4).to_dict("records"),
        "dm_implied": dm_iv.round(4).to_dict("records"),
        "dm_implied_late": dm_iv_late.round(4).to_dict("records"),
        "backtest": {str(c): s.round(4).to_dict() for c, s in bt_sum.items()},
        "backtest_period": {k: s.round(4).to_dict() for k, s in bt_period.items()},
        "trades": [{"date": i.strftime("%Y-%m-%d"), "strike": round(r.strike, 2),
                    "realised": round(r.realised, 2), "pnl": round(r.pnl_always, 3),
                    "trade": bool(r.trade)} for i, r in bt[0].iterrows()],
        "preopen": {"backtest": po_bt, "live": po_live,
                    "example": sheets.loc["2024-08-02"].drop("flag").astype(float).round(4).to_dict()},
        "vix": {"horizons": vix_h.round(4).to_dict("records"), "jump": vix_j},
        "latest": {"date": str(d.index.max().date()),
                   "iv_now": float(data.load(RAW)["iv"].iloc[-1]),
                   "iv_now_date": str(data.load(RAW).index.max().date())},
    }
    (OUT / "site_data.json").write_text(json.dumps(site, indent=1))
    print("Saved tables and site_data.json to", OUT)


if __name__ == "__main__":
    main()
