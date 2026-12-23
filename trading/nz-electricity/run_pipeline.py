"""Run the full pipeline.

    python run_pipeline.py download --start 2022-11 --end 2026-11
    python run_pipeline.py analyse
    python run_pipeline.py all --start 2009-09 --end 2026-11

'analyse' reads every file in data/raw, so download first. Outputs go to outputs/.
"""

import argparse

import pandas as pd

from nzgap import charts, config, cost, download, gap, load, stress, triggers


def analyse(start: str | None = None) -> None:
    hh = load.build_halfhourly(start=start)
    load.save_clean(hh)
    daily = load.daily_table(hh)
    out = config.OUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    # 1. The gap
    freq = gap.frequency_table(hh)
    events = gap.gap_events(hh)
    top = gap.top_events(events)
    durations = gap.duration_summary(events)
    under_stress = gap.gap_under_stress(hh)
    share = gap.monthly_share(hh)
    freq.to_csv(out / "gap_frequency.csv", index=False)
    events.to_csv(out / "gap_events.csv", index=False)
    top.to_csv(out / "top10_gap_events.csv", index=False)
    under_stress.to_csv(out / "gap_under_stress.csv", index=False)
    gap.heatmap_table(hh).to_csv(out / "heatmap_mean_gap.csv")

    recent = hh[hh["rtp"]] if hh["rtp"].any() else hh
    since = f"{recent['date'].min():%B %Y}"
    gap.top_events(gap.gap_events(recent)).to_csv(out / "top10_gap_events_since_rtp.csv", index=False)
    share_tbl = gap.heatmap_table(recent, "share20")
    peak = share_tbl.stack().idxmax()
    charts.heatmap(gap.heatmap_table(recent), "The gap opens in the morning and evening peaks",
                   f"Average Otahuhu minus Benmore price by time of day and month, since {since}. "
                   "Red: Otahuhu dearer. Blue: Benmore dearer",
                   "heatmap_mean_gap.png", kind="diverging", label="Average gap, $/MWh")
    charts.heatmap(share_tbl,
                   f"The hedge is least reliable at {peak[0]:02d}:00 in {charts.MONTHS[peak[1]-1]}, "
                   f"breaking {share_tbl.stack().max():.0f}% of the time",
                   f"Share of half-hours with a gap above $20/MWh, by time of day and month, since {since}",
                   "heatmap_share_over_20.png", kind="sequential", label="% of half-hours")
    charts.histogram(hh)
    charts.monthly_share_chart(share)
    charts.gap_stress_chart(under_stress)

    # 2. Stress and triggers
    stressed = stress.stress_days(daily)
    eps = stress.episodes(daily, stressed)
    eps.to_csv(out / "stress_episodes.csv", index=False)
    signals = triggers.build_signals(daily)
    scores = triggers.score(signals, stressed, eps)
    scores.to_csv(out / "trigger_scores.csv", index=False)
    charts.timeline(daily, signals, eps)
    charts.trigger_chart(scores)

    # 3. Dollars
    monthly = cost.monthly_gap_cost(hh)
    cost_sum = cost.cost_summary(monthly)
    monthly.to_csv(out / "monthly_gap_cost.csv")
    charts.monthly_cost_chart(monthly)

    write_summary(hh, freq, durations, under_stress, top, eps, scores, signals, cost_sum)
    print(f"Done. Outputs in {out}")


def _md(df: pd.DataFrame, floatfmt: str = "{:,.1f}") -> str:
    """Simple markdown table without extra dependencies."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append("–" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(hh, freq, durations, under_stress, top, eps, scores, signals, cost_sum) -> None:
    first, last = hh["date"].min().date(), hh["date"].max().date()
    text = f"""# Otahuhu-Benmore gap: results summary

Data: {len(hh):,} half-hours from {first} to {last}. Gap = Otahuhu minus Benmore ($/MWh).

## How often the gap opens
{_md(freq)}

## How long large gaps last (|gap| > ${config.EVENT_THRESHOLD})
{_md(durations)}

## Is the gap worse when prices are high?
{_md(under_stress)}

## Ten largest gap events (add causes from regulator reports)
{_md(top)}

## Stress episodes (daily average above ${config.STRESS_DAILY_AVG} at either node)
{len(eps)} episodes found. See stress_episodes.csv.

## Trigger comparison (test period after {config.CALIBRATION_END})
Volatility threshold set on calibration data: {signals.attrs.get('vol_threshold', float('nan')):.3f}.
Price triggers use a 30-day spot average as a stand-in for futures settlements.

{_md(scores)}

## Dollar effect on a {config.POSITION_MW} MW monthly hedge across locations
Change in the monthly average gap against its trailing 12-month average.

{_md(cost_sum, "{:,.0f}")}
"""
    (config.OUT_DIR / "summary.md").write_text(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["download", "analyse", "all"])
    p.add_argument("--start", default="2022-11", help="first month, YYYY-MM")
    p.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m"), help="last month, YYYY-MM")
    p.add_argument("--from-date", default=None, help="optional: analyse only from this date, YYYY-MM-DD")
    args = p.parse_args()

    if args.step in ("download", "all"):
        res = download.download_range(args.start, args.end)
        print({k: len(v) for k, v in res.items()})
    if args.step in ("analyse", "all"):
        analyse(start=args.from_date)


if __name__ == "__main__":
    main()
