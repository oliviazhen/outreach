"""
Build the interactive results page: docs/index.html (for GitHub Pages).

Reads the outputs of steps 3-5, fits the live models on every known day
(as 6_sheet.py does), and writes everything into site/template.html as one
data block, so the page works on its own with no server.

Run after the pipeline:  python build_site.py
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs")
DOCS = Path("docs")


def _step(file: str):
    spec = importlib.util.spec_from_file_location(file.split(".")[0][2:], file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


direction = _step("3_direction.py")
magnitude = _step("4_magnitude.py")
sheet = _step("6_sheet.py")


def live_model() -> dict:
    """Coefficients fitted on every known day: what the interactive sheet runs on."""
    d = direction.load()
    b_dir = direction.fit(d[direction.FULL].to_numpy(), d["ret"].to_numpy())

    x = magnitude.load()
    y = np.log(x["target_var"].clip(lower=magnitude.FLOOR)).to_numpy()
    Xb, Xo = magnitude.features(x, False), magnitude.features(x, True)
    bb, sb = magnitude.fit(Xb, y)
    bo, so = magnitude.fit(Xo, y)
    adj = magnitude.vol(Xo, bo, so) - magnitude.vol(Xb, bb, sb)

    today = sheet.sheet()
    r2 = (100 * x["ret"]) ** 2 * magnitude.ANNUAL       # history as of the last known day
    return {
        "dir": b_dir.tolist(),                           # [a, S&P, VIX, AUD] on 100*log moves
        "base": bb.tolist(), "base_smear": sb,
        "over": bo.tolist(), "over_smear": so,
        "floor": magnitude.FLOOR,
        "caution": float(np.quantile(adj, magnitude.CAUTION)),
        "alert": float(np.quantile(adj, magnitude.ALERT)),
        "adj_pct": [float(np.quantile(adj, q)) for q in np.linspace(0, 1, 101)],
        "hist": {"rv_d": float(np.sqrt(r2.iloc[-1])), "rv_w": float(np.sqrt(r2.iloc[-5:].mean())),
                 "rv_m": float(np.sqrt(r2.iloc[-22:].mean())), "iv": float(x["vix"].iloc[-1])},
        "last_day": f"{x.index[-1]:%a %d %b %Y}",
        "today": {"date": f"{pd.Timestamp(today['date']):%a %d %b %Y}",
                  "sp": round(today["sp_pct"], 2), "vix": round(today["vix_pct"], 1),
                  "aud": round(today["aud_pct"], 2)},
    }


def presets() -> list[dict]:
    """Real nights from the test period, with what actually happened next."""
    o = pd.read_csv("data_clean/asx_overnight.csv", parse_dates=["date"], index_col="date")
    m = pd.read_csv(OUT / "asx_magnitude.csv", parse_dates=["date"], index_col="date")
    out = []
    for day, label in [("2018-02-06", "6 Feb 2018: US volatility shock"),
                       ("2024-12-19", "19 Dec 2024: Fed sell-off"),
                       ("2020-03-13", "13 Mar 2020: COVID crash")]:
        r = o.loc[day]
        out.append({"label": label,
                    "sp": round(100 * np.expm1(r["dsp"]), 2), "vix": round(100 * np.expm1(r["dvix"]), 1),
                    "aud": round(100 * np.expm1(r["daud"]), 2),
                    "actual": round(100 * r["ret"], 2), "actual_x": round(float(m.loc[day, "actual_move_x"]), 2),
                    "flag_then": m.loc[day, "flag"]})
    return out


def results() -> dict:
    summ = pd.read_csv(OUT / "asx_direction_summary.csv", index_col=0)
    dpred = pd.read_csv(OUT / "asx_direction.csv", parse_dates=["date"], index_col="date")
    mag = pd.read_csv(OUT / "asx_magnitude.csv", parse_dates=["date"], index_col="date")
    bt = pd.read_csv(OUT / "asx_backtest.csv", index_col=0)
    by_year = pd.read_csv(OUT / "asx_backtest_by_year.csv", index_col=0)

    strong = dpred[dpred["strong"]]
    strong_year = strong.groupby(strong.index.year)["right"].agg(["mean", "size"])

    flags = mag.groupby("flag").agg(days=("flag", "size"), expected=("exp_move_x", "mean"),
                                    actual=("actual_move_x", "mean")).reindex(["normal", "caution", "alert"])
    flags["share"] = flags["days"] / len(mag)

    recent = dpred[["pred", "actual"]].join(mag[["flag", "exp_move_x", "actual_move_x"]]).tail(10)

    def q(v_b, v_o):
        return float(magnitude.qlike(v_o ** 2, mag["target_var"]) / magnitude.qlike(v_b ** 2, mag["target_var"]) - 1)

    return {
        "period": f"{mag.index[0]:%b %Y} – {mag.index[-1]:%b %Y}", "days": int(len(mag)),
        "direction": [{"model": k, **{c: (None if pd.isna(v) else float(v)) for c, v in r.items()}}
                      for k, r in summ.iterrows()],
        "strong_year": [{"year": int(y), "hit": float(r["mean"]), "n": int(r["size"])} for y, r in strong_year.iterrows()],
        "flags": [{"flag": k, **{c: float(v) for c, v in r.items()}} for k, r in flags.iterrows()],
        "qlike_gain": q(mag["vol_base"], mag["vol_overnight"]),
        "rules": [{"rule": k, "days": float(r["share_of_days"]), "losses": float(r["share_of_losses"]),
                   "move": float(r["avg_move_x"])} for k, r in bt.iterrows()],
        "loss_year": [{"year": int(y), "alert": float(r["alert_share_of_losses"]),
                       "wide": float(r["caution_or_alert_share_of_losses"])} for y, r in by_year.iterrows()],
        "recent": [{"date": f"{i:%a %d %b}", "pred": round(r["pred"], 2), "actual": round(r["actual"], 2),
                    "flag": r["flag"], "exp_x": round(r["exp_move_x"], 2), "act_x": round(r["actual_move_x"], 2)}
                   for i, r in recent.iterrows()],
    }


def main() -> None:
    data = {"model": live_model(), "presets": presets(), "results": results()}
    html = Path("site/template.html").read_text().replace("__DATA__", json.dumps(data))
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(html)
    print(f"Wrote docs/index.html ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
