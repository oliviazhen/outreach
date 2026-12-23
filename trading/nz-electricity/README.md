# Otahuhu–Benmore gap and stress triggers

Measures when New Zealand's two electricity futures reference prices, Otahuhu (OTA2201) and Benmore (BEN2201), split apart, and tests when a market maker should switch to stress-mode quoting. Uses the Electricity Authority's free half-hourly final prices.

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q          # 8 tests, should all pass
```

## Run it

Start with the period since real-time pricing (November 2022). It's about 50 files, roughly 500 MB:

```bash
python run_pipeline.py download --start 2022-11 --end 2026-11
python run_pipeline.py analyse
```

For the full history needed by the trigger test (thresholds are set on data up to 2017), download from September 2009. It's about 2 GB:

```bash
python run_pipeline.py download --start 2009-09 --end 2026-11
python run_pipeline.py analyse
```

Downloads resume, so files already on disk are skipped. If the loader can't find a column, the error lists the file's column names. Add the right one to `COLUMN_HINTS` in `nzgap/load.py`.

## What comes out (in `outputs/`)

| File | What it shows |
| --- | --- |
| `summary.md` | All headline results in one page |
| `heatmap_mean_gap.png` | Average gap by time of day and month, since real-time pricing |
| `heatmap_share_over_20.png` | How often the gap is above $20, by time of day and month |
| `gap_histogram.png` | Distribution of half-hourly gaps |
| `monthly_share_over_20.png` | Monthly share of half-hours with a gap above $20 |
| `stress_timeline.png` | Stress episodes, price triggers and volatility trigger over time |
| `top10_gap_events.csv` | Ten largest gap events. Fill in the `cause` column from regulator reports |
| `stress_episodes.csv` | Dated stress episodes |
| `trigger_scores.csv` | Coverage, warnings, lead time and false alarms for each trigger |
| `monthly_gap_cost.csv` | Monthly gap moves in dollars for a 12 MW hedge across locations |

## Pipeline

1. **Download** monthly final price files (`nzgap/download.py`).
2. **Clean**: keep the two nodes, match them half-hour by half-hour, flag real-time pricing (`nzgap/load.py`).
3. **Gap**: frequency, direction, timing, event runs and duration (`nzgap/gap.py`).
4. **Stress**: days with a daily average above $300 at either node, grouped into episodes (`nzgap/stress.py`).
5. **Triggers**: a market maker's proposed $500 and $750 price triggers on a 30-day spot average, against a volatility trigger calibrated on data to 2017 and tested after. Each trigger uses only the previous day's information (`nzgap/triggers.py`).
6. **Cost**: monthly average gap moves converted to dollars (`nzgap/cost.py`).
7. **Charts and summary** (`nzgap/charts.py`, `run_pipeline.py`).

All settings (thresholds, windows, position size) are in `nzgap/config.py`.

## Limits

- The proposed price triggers apply to futures settlement prices, which aren't public. The 30-day spot average is a stand-in.
- Prices before and after 1 November 2022 come from different pricing systems. Compare the two periods, don't pool them blindly.
- Daylight-saving days have 46 or 50 trading periods, so clock times are approximate on those two days.
- Stress is defined from prices, which favours price triggers. Consider also defining it from exemptions or hydro storage.

## Testing without the real data

`python make_mock_data.py` writes invented price files in the same layout, so you can check the pipeline runs. Delete `data/raw` before downloading the real files.
