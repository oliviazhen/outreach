# Which trading signals keep working?

**Hundreds of share-picking signals have been published. Can you tell, on publication day, which ones will last?**

[Interactive page](https://oliviazhen.github.io/outreach/investment-management/signal-health/docs/) · [Read the paper](docs/report.pdf)

Monthly returns of 203 published signals for US shares, to December 2025. Each signal is judged by three checks using only what was known the year it was published, then followed from the next year on.

## Results

| Checks passed | Signals | Original study, % a month | After publication | After publication and costs |
| --- | --- | --- | --- | --- |
| 0 | 19 | 0.30 | 0.06 | -0.20 |
| 1 | 51 | 0.44 | 0.19 | -0.07 |
| 2 | 75 | 0.78 | 0.33 | +0.12 |
| 3 | 58 | 0.91 | 0.40 | +0.21 |

- **Expect less than half.** The average signal keeps 42% of its original return after publication.
- **Weak evidence is the clearest warning.** 28% of signals with a t-statistic below 3 went on to lose money, against 8% of the rest.
- **The checks pick better signals, not longer-lasting ones.** Signals that pass all three earn more mainly because they started higher. As a forecast, the checks add nothing to the original return.

## Run it

```
pip install -r requirements.txt
python pipeline.py                     # each step checks itself
python -m pytest tests/checks.py -v    # recalculates key results separately
python build_site.py                   # rebuilds the paper and docs/index.html (needs LaTeX with the acmart class, and pandoc)
```

Download the data first: see `data_raw/README.md`.

| Step | File | What it does |
| --- | --- | --- |
| 1 | `1_measure.py` | Measures every signal before, between and after publication |
| 2 | `2_checks.py` | Tests the three checks |
| 3 | `3_cases.py` | The examples on the page |

`rules.json` holds every choice made. The paper is in `report/template.tex`, and `build_site.py` fills in its numbers from `outputs/`.

## Limits

- The thresholds are round numbers, written down after a first look at pooled results.
- One signal earning 5.5% a month is left out of the averages. `outputs/robust.csv` shows the effect of including it.
- Trading costs are assumed, and the cost of borrowing shares isn't included.

*Independent student project. Source: Chen and Zimmermann, Open Source Cross-Sectional Asset Pricing, October 2026 release (CC BY 4.0). Not affiliated with any company. Not investment advice.*
