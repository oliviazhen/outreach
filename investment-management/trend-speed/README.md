# Trend speed and the 2024–25 trend-following drawdown

Interactive results page: `docs/index.html` (download it and open it in a browser).

**Which trend speeds lost money in the 2024–25 drawdown, which drove the recovery, and would blending speeds have helped?**

Five moving-average trend speeds, from about two weeks to a year, traded on 12 futures and currency markets
(equity indices, bonds, commodities, currencies) from 2008 to 2026. Every market is risk-scaled, every speed
runs at 10% a year, positions use only yesterday's information, and results are after trading costs.

## Results (Oct 2008 – Dec 2026, net of costs)

**By speed**

| Speed | Crossover (days) | Avg holding | Annual return | Sharpe | Worst drawdown | Costs a year |
| --- | --- | --- | --- | --- | --- | --- |
| Very fast | 2 / 8 | 5 days | −5.5% | −0.52 | −70% | 4.4% |
| Fast | 4 / 16 | 9 days | −2.0% | −0.19 | −43% | 2.3% |
| Medium | 8 / 32 | 18 days | +0.5% | 0.05 | −30% | 1.3% |
| Slow | 16 / 64 | 34 days | +3.4% | 0.33 | −25% | 0.8% |
| Very slow | 32 / 128 | 56 days | +4.7% | 0.46 | −19% | 0.6% |

**By regime (total return, %)**

| Speed | 2008 crisis | 2009 reversal | 2022 trends | **2024–25 drawdown** | **Recovery** |
| --- | --- | --- | --- | --- | --- |
| Very fast | +2.2 | −7.9 | +5.2 | **−1.3** | −19.9 |
| Fast | +3.4 | −1.7 | +12.9 | −4.6 | −12.8 |
| Medium | +4.3 | +0.6 | +13.1 | −8.6 | −2.3 |
| Slow | +4.3 | +1.0 | +14.2 | **−10.8** | +5.7 |
| Very slow | +3.4 | −4.4 | +18.7 | −10.0 | **+12.3** |

- **The drawdown was a slow-trend event.** Slow and very slow lost about 10%, very fast about 1%.
  The losses came mostly from **bonds and currencies** (very slow: −6.7 and −5.8 points), while commodities earned money.
- **The same slow speeds led the recovery** (+12.3%), while fast speeds kept losing.
- **Fast speeds don't pay after costs.** Gross returns are close to zero, and they trade ~12x more than very slow,
  so costs of 2–4% a year push them well below zero.

**Blending speeds** (weights set every 21 days from past data only, each blend scaled to 10% a year)

| Blend | Annual return | Sharpe | Worst drawdown | 2024–25 drawdown | Recovery |
| --- | --- | --- | --- | --- | --- |
| Equal weight | −0.6% | −0.06 | −32% | −7.0% | −5.1% |
| Past 3-year Sharpe | +1.8% | 0.17 | −25% | −10.5% | −1.0% |
| Recent winners (12 months) | −1.4% | −0.13 | −41% | −10.2% | −3.1% |
| Very slow alone (hindsight) | +4.7% | 0.46 | −18% | −9.3% | +12.5% |

Blending lowered the drawdown loss (equal weight −7.0% vs −10% for slow speeds), but only by holding speeds that
lose money after costs. Weighting by long-run past Sharpe learns to favour slow speeds (55% very slow on average);
chasing last year's winners did worst.

**Can disagreement between speeds warn of a slow-trend drawdown?** No. When the fast signals turn against
the slow trend, the slow trend does no worse over the next month (t = 0.24), and cutting slow positions on
disagreement lowered returns (4.7% → 3.8% a year for a 50% cut) while saving only 0.3 points in the 2024–25
drawdown. Short-term reversals are usually pullbacks inside a trend that continues.

**Morning check** (`9_morning.py`, top of the dashboard): for each market, the slow trend's direction, whether the
fast signals disagree, and how often the slow trend was still right after similar days in that market,
giving a hold or review call; plus a drawdown gauge against the strategy's own history.

## Pipeline

| Step | File | What it does |
| --- | --- | --- |
| 1 | `1_cleaning.py` | Loads the 12 downloads; month-first dates; removes bond-futures roll jumps; fixes one bad SPI print |
| 2 | `2_scaling.py` | Sizes each market to 10% a year from past volatility |
| 3 | `3_signals.py` | Five EWMA crossover speeds, volatility-normalised, capped at ±2 |
| 4 | `4_returns.py` | P&L per speed: equal risk per asset class, 10% volatility target per speed, costs by asset class |
| 5 | `5_attribution.py` | Results by regime, by asset class, by year; each speed's worst drawdown |
| 6 | `6_blend.py` | Walk-forward blends of the five speeds |
| 7 | `7_positions.py` | Today's signals at every speed, and where the speeds disagree |
| 8 | `8_warning.py` | Does disagreement between speeds predict slow-trend losses, and does cutting on it help? |
| 9 | `9_morning.py` | The morning check: hold/review per market, drawdown gauge, changes since yesterday |

```
pip install -r requirements.txt
python pipeline.py                     # runs steps 1-9; each step checks itself
python -m pytest tests/checks.py -v    # 17 tests
python build_site.py                   # rebuilds the results page, docs/index.html
```

Data (Investing.com) isn't included: see `data_raw/README.md`.

## Limits

- 12 markets and simple costs: a stylised version of what a systematic fund trades.
- Roll jumps are removed only for the two bond futures; other markets' rolls are smaller and partly absorbed by risk scaling.
- Gold, AUD/USD and EUR/USD use spot prices (the free futures files had gaps).
- Blending speed returns ignores trades that offset across speeds, so blend costs are slightly overstated.

*Independent student project using public data. Not investment advice.*
