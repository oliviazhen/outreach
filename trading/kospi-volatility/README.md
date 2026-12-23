# Kospi volatility: the premium, the forecast, and a pre-open sheet

**Live page:** https://oliviazhen.github.io/kospivol/

Do KOSPI 200 options price volatility correctly, and can a desk see trouble coming
before the Korean open? This project measures the volatility risk premium in Kospi
options from 2013 to 2026, tests which model forecasts volatility best, backtests
selling volatility, and turns the findings into a pre-open sheet a trader could read
before 9 am Seoul.

## Findings

| | Result |
| --- | --- |
| Premium (VKOSPI minus realised), 2013–2026 | +0.92 vol points, about 5% of implied (Newey-West t = 2.07) |
| 2013–2023 vs 2024–2026 | +1.56 vs −1.41 points; 2026 alone −4.7 |
| In variance (what a seller is paid on) | no premium (t = −0.48): a few crashes wipe out the gains |
| Calm / normal / stressed markets | 0.52 / 1.13 / 1.11 points; worst day −14 / −25 / −44 |
| Movement from up days on sellers' worst days | 39% before 2024, 46% in 2026: the upside stopped being safe |
| Best forecast of next month's volatility | VKOSPI itself (QLIKE 0.200); beats history-based HAR (DM t = −2.2) |
| Selling one-month variance swaps monthly, 2016–2026 | −59 vol points before costs: +37 before 2024, −96 after |
| Overnight US VIX rise in the top 5% (above 14%) | Kospi's next move 1.35× what VKOSPI priced, vs 0.88× on other days |
| Pre-open sheet, 2,525 mornings | open direction right 85% of the time (gaps > 0.5%); alert mornings are 4% of days but hold 17% of a hedged seller's losses |

## How it works

```
data_raw/ ──▶ data.py ──▶ premium.py ──▶ regimes.py, updown.py      what happened
                      └─▶ forecast.py ──▶ evaluate.py                could it be predicted?
                      └─▶ backtest.py                                did selling pay?
                      └─▶ vix.py, preopen.py                         what to do before the open
run_all.py runs everything and writes outputs/; build_site.py writes docs/index.html.
```

| Module | What it does |
| --- | --- |
| `data.py` | Loads KOSPI 200 and VKOSPI; realised volatility over the next 21 trading days and the past day, week and month |
| `premium.py` | The premium in vol points, variance and share of implied; Newey-West t-stats (21 lags, because windows overlap) |
| `regimes.py` | Calm / normal / stressed thirds by last month's realised volatility |
| `updown.py` | Splits each month's realised variance into up-day and down-day parts |
| `forecast.py` | Walk-forward forecasts from five models (last month, VKOSPI, HAR, HAR + VKOSPI, + downside), log-HAR, refitted every 21 days on targets already known |
| `evaluate.py` | QLIKE scores and Diebold–Mariano tests |
| `backtest.py` | Monthly one-month variance swaps sold at VKOSPI, always or when the forecast expects a premium |
| `vix.py` | Does the overnight VIX change improve next-day, week and month forecasts? |
| `preopen.py` | The pre-open sheet: expected gap, expected move vs VKOSPI, vol adjustment and flag, with a walk-forward backtest |

## Run it

```bash
pip install -r requirements.txt
# put the five price files in data_raw/ (see data_raw/README.md)
python run_all.py        # about 30 seconds; writes outputs/
python build_site.py     # writes docs/index.html
python -m pytest -q      # 8 tests
```

## Design choices

- **No look-ahead.** A day's target needs the next 21 days, so a model used on day *i* is fitted only on days at least 21 earlier. Overnight US moves are matched to the US session that closed before the next Korean open (tests cover weekends and Korean holidays).
- **Honest statistics.** Neighbouring windows share 20 of 21 days, so every t-stat is Newey-West.
- **Logs for forecasting.** Variance models are fitted in logs so one extreme day can't drag the fit. Monthly forecasts use the s²/2 mean correction; daily forecasts use Duan's smearing estimator, because one day's squared return is far from normal in logs.

## Limitations

- Index closes stand in for futures, and variance swap strikes are taken as VKOSPI, so real fills would differ.
- No strike-by-strike option prices, so skew is inferred from realised up and down moves, not measured from the smile.
- Daily data only: intraday timing around the open is approximate.
- 252 trading days a year is used to annualise; Korea trades about 246 (about 1% difference in volatility).
- Regime cut-offs use the full sample, so regimes describe the data rather than form a trading rule.

Independent student research. Not affiliated with or endorsed by any trading firm. Not investment advice.
