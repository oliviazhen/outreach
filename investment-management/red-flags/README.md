# Which red flags are worth watching?

**Sixteen warning signs in company accounts, tested on Australian listed companies. Which ones work, and is it better to pick the best or use them all?**

[Interactive page](https://oliviazhen.github.io/outreach/investment-management/red-flags/docs/) · [Read the paper](docs/report.pdf)

Each month, companies are ranked on one warning sign. The result is the return of the third showing it least minus the third showing it most, from 1991 to 2025. Positive means the flag was worth heeding.

## Results

| Flags used, 2008 to 2025 | % a month | Return for risk | Worst fall |
| --- | --- | --- | --- |
| A typical single flag | 0.27 | 0.39 | -27% |
| Three that had worked by 2007 | 0.36 | 0.74 | -13% |
| All sixteen together | 0.27 | 0.95 | -7% |

- **Half have worked.** Eight of sixteen since 2008, when luck alone would give fewer than one.
- **A good record said little about the next one.** All three proven flags kept working, but so did five that had not been proven.
- **Together beats best.** All sixteen earned the same as a typical flag with less than half the risk.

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
| 1 | `1_flags.py` | Measures each flag before and after 2008 |
| 2 | `2_results.py` | Tests past records, combinations and luck |
| 3 | `3_cases.py` | The examples on the page |

`rules.json` holds every choice made. The paper is in `report/template.tex`, and `build_site.py` fills in its numbers from `outputs/`.

## Limits

- The sixteen were settled after a first look at a longer list of 24. The result is similar on all 24 (`outputs/longer.json`).
- Flags are averaged one at a time. How many flags a single company shows isn't in this data.
- Trading costs and the cost of borrowing shares aren't included. Results are averages, and say nothing about any one company.

*Independent student project. Source: Jensen, Kelly and Pedersen, Global Factor Data, Australia (CC BY-NC 4.0). Not affiliated with any company. Not investment advice.*
