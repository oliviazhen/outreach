"""Run the whole pipeline: load -> measure -> forecast -> tables, charts and the interactive page.

    python run_all.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates  # noqa: F401
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from batteryfx.load import STATES, load_postcodes, monthly_by_state  # noqa: E402
from batteryfx.model import (FORECAST_MONTHS, PLENTI_1H27_RENEWABLES, forecast, measure,  # noqa: E402
                             quarters, range_multipliers, region, stakes)
from batteryfx.rebate import rebate  # noqa: E402

OUT = ROOT / "outputs"
EXPECTED_TOTAL = 582_649  # total installs in the CER file's own "Total" column


def step(n, text):
    print(f"\n[{n}] {text}")


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "charts").mkdir(exist_ok=True)

    step(1, "Load CER postcode files")
    pc = load_postcodes()
    total = int(pc["inst"].sum())
    assert total == EXPECTED_TOTAL, f"installs {total} != file total {EXPECTED_TOTAL}"
    print(f"    {pc.postcode.nunique()} postcodes, {pc.month.nunique()} months, {total:,} batteries (matches file total)")

    step(2, "Check the rebate formula against the published examples")
    for kwh, now, later in [(5, 1258, 925), (10, 2516, 1850), (13.5, 3367, 2479), (27, 5476, 3182)]:
        assert rebate(kwh, 2026, 12) == now and rebate(kwh, 2027, 4) == later
    print("    5, 10, 13.5 and 27 kWh: Dec 2026 and Apr 2027 rebates match")

    step(3, "Monthly totals by state")
    m = monthly_by_state(pc)
    m.to_csv(OUT / "monthly_by_state.csv", index=False)
    aus = m[m.state == "AUS"].set_index("month")
    print(aus[["inst", "mwh", "avg_kwh", "stc_per_kwh"]].round(2).to_string())

    step(4, "Measure the response to the 2026 rebate changes")
    regions = {}
    for s in ["AUS"] + STATES:
        d = m[m.state == s].sort_values("month")
        regions[s] = region(d.inst.values, d.kwh.values)
    rows = []
    for s, r in regions.items():
        k = stakes(r)
        rows.append({
            "state": s, "normal_before": r.I.pre, "normal_after": r.I.post,
            "rush_installs": r.I.rush, "rush_months": r.I.rush_months,
            "installs_change": r.I.level, "capacity_change": r.C.level,
            "april_capacity_x_normal": r.mwh[9] / r.C.pre, "april_installs_x_normal": r.inst[9] / r.I.pre,
            "avg_kwh_feb26": r.size_feb, "avg_kwh_apr26": r.mwh[9] * 1000 / r.inst[9], "avg_kwh_now": r.size_now,
            "stake_may26": k.may26, "stake_feb_apr27": k.rush27, "k_rush": k.k_rush,
        })
    meas = pd.DataFrame(rows)
    meas.to_csv(OUT / "measures_by_state.csv", index=False)
    print(meas[["state", "rush_months", "installs_change", "capacity_change", "april_capacity_x_normal", "avg_kwh_now"]].round(3).to_string(index=False))

    step(5, "Forecast Oct 2026 - Jun 2027 (installs and capacity, with range)")
    lo_hi = range_multipliers(regions)
    print(f"    range multipliers (weakest/strongest of NSW, VIC, QLD, SA): {lo_hi[0]:.2f} / {lo_hi[1]:.2f}")
    frows = []
    for s, r in regions.items():
        if s in ("ACT", "TAS", "NT"):
            continue
        k = stakes(r)
        for name, resp in (("installs", r.I), ("mwh", r.C)):
            f, lo, hi = forecast(resp, k), forecast(resp, k, lo_hi[0]), forecast(resp, k, lo_hi[1])
            for i, mo in enumerate(FORECAST_MONTHS):
                frows.append({"state": s, "measure": name, "month": mo, "forecast": f[i], "low": min(lo[i], hi[i]), "high": max(lo[i], hi[i])})
    pd.DataFrame(frows).to_csv(OUT / "forecast_monthly.csv", index=False)

    step(6, "Plenti renewable originations by financial quarter (Australia)")
    q = pd.DataFrame(quarters(regions["AUS"], lo_hi))
    q.to_csv(OUT / "quarters.csv", index=False)
    show = q.copy()
    for c in ["originations", "low", "high", "no_change", "count_only"]:
        show[c] = (show[c] / 1e6).round(0)
    print(show[["quarter", "installs", "avg_kwh", "mwh", "originations", "low", "high", "no_change", "vs_no_change", "count_only"]].round(2).to_string(index=False))
    cal = regions["AUS"].inst[9:15].sum()
    print(f"    calibration: ${PLENTI_1H27_RENEWABLES/1e6:.0f}m / {cal:,.0f} batteries (Apr-Sep 2026) = ${PLENTI_1H27_RENEWABLES/cal:,.0f} per battery")

    step(7, "Charts")
    charts(regions, q)

    step(8, "Build the interactive page (docs/index.html)")
    build_site(m)
    print("\nDone. Open docs/index.html in a browser.")


def charts(regions, q):
    a = regions["AUS"]
    k = stakes(a)
    rec = pd.period_range("2025-07", "2026-09", freq="M").to_timestamp()
    fc_idx = pd.period_range("2026-10", "2027-06", freq="M").to_timestamp()
    lo, hi = range_multipliers(regions)
    f, flo, fhi = forecast(a.C, k), forecast(a.C, k, lo), forecast(a.C, k, hi)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rec, a.mwh[:15], color="#10223a", lw=2.5, label="Recorded")
    ax.plot([rec[-1], fc_idx[0]], [a.mwh[14], a.mwh[15]], color="#7b8798", lw=2, ls=":", label="Oct 2026 (still being filed)")
    ax.fill_between(fc_idx, pd.Series(flo).clip(upper=fhi).values, pd.Series(fhi).clip(lower=flo).values, color="#ff7a1a", alpha=.2, label="Range")
    ax.plot([rec[-1], *fc_idx], [a.mwh[14], *f], color="#ff7a1a", lw=2.5, ls="--", label="Forecast")
    for d, t in [("2026-01-01", "1 Jan 2026"), ("2026-05-01", "1 May 2026"), ("2027-04-01", "1 Apr 2027")]:
        ax.axvline(pd.Timestamp(d) - pd.Timedelta(days=15), color="#7b8798", ls=":", lw=1)
        ax.text(pd.Timestamp(d) - pd.Timedelta(days=12), ax.get_ylim()[1] * 0.97, t, fontsize=9, color="#4a5a70", va="top")
    ax.set_title("Battery capacity installed a month, Australia (MWh)", loc="left", fontsize=13)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .9))
    fig.tight_layout()
    fig.savefig(OUT / "charts" / "capacity_forecast.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = range(len(q))[::-1]
    ax.barh(list(y), q.originations / 1e6, color="#ff7a1a", height=.55)
    ax.errorbar(q.originations / 1e6, list(y), xerr=[(q.originations - q.low) / 1e6, (q.high - q.originations) / 1e6], fmt="none", ecolor="#10223a", capsize=5)
    ax.axvline(q.no_change.iloc[0] / 1e6, color="#10223a", ls="--", lw=1.5)
    ax.set_yticks(list(y), [f"{a}\n{b}" for a, b in zip(q.quarter, q.months)])
    for yi, v, h, ch in zip(y, q.originations / 1e6, q.high / 1e6, q.vs_no_change):
        ax.text(max(v, h) + 3, yi, f"${v:.0f}m ({ch:+.0%})", va="center", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_title("Plenti renewable originations by quarter (dashed: no change)", loc="left", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, (q.high.max() / 1e6) * 1.35)
    ax.set_xlabel("$m")
    fig.tight_layout()
    fig.savefig(OUT / "charts" / "quarters.png", dpi=150)
    plt.close(fig)
    print("    outputs/charts/capacity_forecast.png, outputs/charts/quarters.png")


def build_site(m):
    months = sorted(m.month.unique())
    data = {"months": [pd.Timestamp(x).strftime("%Y-%m") for x in months], "asof": "31 Oct 2026", "series": {}}
    for s, d in m[m.state != "OTHER"].groupby("state"):
        d = d.sort_values("month")
        data["series"][s] = {"inst": [int(x) for x in d.inst], "kwh": [round(float(x)) for x in d.kwh]}
    (OUT / "site_data.json").write_text(json.dumps(data, separators=(",", ":")))
    html = (ROOT / "site" / "template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "index.html").write_text(html)
    print("    docs/index.html (data inlined, ready for GitHub Pages)")


if __name__ == "__main__":
    main()
