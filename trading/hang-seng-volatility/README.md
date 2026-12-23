# hsivol: forecasting the volatility risk premium in Hang Seng Index options

Olivia Zhen, University of Sydney. Independent research.

**Interactive write-up:** open `index.html` (or the GitHub Pages link for this repo).

**Question.** Can the volatility premium in Hang Seng options be forecast, and are sellers
still paid for the risk just before a market turns?

The premium is the gap between the volatility options price in (implied) and the volatility
that follows (realised). Option sellers such as market makers earn it on average, but it can
vanish or turn sharply negative in a sell-off, which is exactly when they must keep quoting.

## Key results

| Finding | Number |
|---|---|
| Average premium, 2001 to 2021 vs Oct 2025 onward | 2.8 vs 1.5 vol points |
| Premium as a share of implied vol, calm / normal / stressed (2001 to 2021) | 12.0 / 12.2 / 12.7% |
| Calm-market premium since 2025 | −1.0% of implied vol, sellers lost on 49% of calm days |
| Weight on implied variance in the HAR + implied model | 0.97 (t 3.9) |
| Implied vol vs HAR forecast, Diebold-Mariano | t −3.88 |
| Months the forecast skipped that were losing months | 0 of 10 |
| Sharpe, sell every month vs timed (before costs) | 0.64 vs 0.52 |
| Delta-hedged vs unhedged straddles, average after costs | +HK$1,099 vs −HK$6,143 |

Full tables are in `results/`, charts in `figures/`.

## Data

| Layer | Implied vol | Realised vol | Period |
|---|---|---|---|
| Recent | own 30-day VIX-style index from every HSI option in the HKEX daily reports | front-month HSI futures | Oct 2025 to Dec 2026 |
| Long | VHSI (Investing.com export) | Hang Seng Index closes (Yahoo Finance) | 2001 to Apr 2021 |

The recent layer's 30-day index reproduces the official VHSI to within 0.1 vol points
(19.07 against 19.15 on 11 Dec 2026), so the two layers are comparable.

## Pipeline

| Stage | Script | What it does | Main output |
|---|---|---|---|
| 1 | `download_hkex.py`, `download_history.py` | HKEX daily option and futures reports, HSI closes, VHSI | `data/raw/` |
| 2 | `parse_hkex.py` | reports into tables | `data/clean/options.csv.gz`, `futures.csv.gz` |
| 3 | `clean_hkex.py` | expiry dates, futures as underlying, filters, Black-76 implied vol | `data/clean/surface.csv.gz` |
| 4 | `surface.py` | daily 30-day implied vol and realised vol | `data/clean/daily_vol.csv` |
| 5 | `premium.py` | premium size, significance, behaviour by regime and year | `data/clean/premium.csv`, `results/premium_*.csv`, figures 1 and 2 |
| 6 | `forecast.py` | five forecasting models, strictly out of sample | `data/clean/forecasts.csv`, `results/har_coefficients.csv` |
| 7 | `evaluate.py` | QLIKE, MSE, Diebold-Mariano, Mincer-Zarnowitz, by regime | `results/eval_*.csv`, figure 3 |
| 8 | `backtest.py` | variance swaps (both layers), delta-hedged straddles (HKEX prices) | `results/backtest_*.csv`, figures 4 and 5 |

`vol_tools.py` holds the shared maths (realised vol, Newey-West, loss functions, chart style).

## Run it

```zsh
python download_hkex.py download --start 2025-10-01 --end 2026-12-31
python download_history.py --vhsi-file data/"HSI Volatility Historical Data.csv"
python run_all.py              # runs the pipeline with input and output checks
python run_all.py --from 5     # rerun from a later stage
python -m pytest -q tests      # 15 tests
```

Needs pandas, numpy, scipy, matplotlib, requests and yfinance.

## Methods in brief

- **Implied variance.** CBOE VIX method on out-of-the-money options, interpolated to 30 days in total variance.
- **Realised variance.** Sum of squared daily log returns over 21 trading days, annualised. Futures returns are only taken within one contract, so rolls create no false moves.
- **Premium.** `iv^2 - rv^2` (variance swap units) and `iv - rv` (vol points).
- **Models.** Naive, implied, HAR (Corsi 2009), HAR plus implied variance, HAR plus implied and downside variance (Patton and Sheppard 2015).
- **No look-ahead.** Long-layer models are refit every 21 days on rows whose outcome was already known. Recent-layer forecasts use coefficients from the long layer only.
- **Inference.** Newey-West standard errors with 21 lags throughout, because 21-day windows overlap.
- **Stress.** Days split into thirds by the previous month's realised vol, known on the day.

## Limitations

- The recent layer has about 13 independent months, so its tests have little power. The long layer carries the statistical weight.
- Long-layer realised vol uses index closes, the recent layer uses futures settles.
- VHSI is missing from April 2021 to September 2025 in the free data.
- The backtest assumes 3 index points of cost per option leg and no other costs or margin.
- The interest rate is fixed at 3%.

## References

Andersen, Fusari and Todorov (2017). Short-term market risks implied by weekly options. *Journal of Finance*.
Bakshi and Kapadia (2003). Delta-hedged gains and the negative market volatility risk premium. *Review of Financial Studies*.
Carr and Wu (2009). Variance risk premiums. *Review of Financial Studies*.
Cheng (2019). The VIX premium. *Review of Financial Studies*.
Corsi (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*.
Patton (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*.
Patton and Sheppard (2015). Good volatility, bad volatility. *Review of Economics and Statistics*.

---
Independent student research. Not affiliated with or endorsed by HKEX or any trading firm. Not investment advice.
