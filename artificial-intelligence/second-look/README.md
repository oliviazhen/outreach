# Second Look

**[Open the interactive page](https://oliviazhen.github.io/outreach/artificial-intelligence/second-look/docs/)**

A review analyst for AI teams. It checks an AI's answer against the source report and tells a manager which answers to read first.

## How it works

| Check | What it does |
|---|---|
| Source | Finds each figure in the report and gives its page |
| Label | Compares the words around a figure with the words beside it in the report |
| Sums | Redoes each calculation |
| Second opinion | Compares the answer with other AIs |

The checks are ordinary code and never call an AI. A random forest turns them into a risk score.

## What it found

50 of 150 questions were set aside before the checks were written, then used once. On those 288 answers (39 wrong):

| Share checked | Second Look | Longest first |
|---|---|---|
| 20% | 67% | 51% |
| 30% | 74% | 64% |
| 50% | 90% | 82% |

It's a small test. On the practice questions, checking 30% found 54%, the same as longest first. The AI systems date from 2023.

## Run it

```
pip install -r requirements.txt
python model.py               # about two minutes
python build_page.py          # rebuilds docs/index.html
python -m pytest tests -q     # needs Node for one test
```

`review.py` has the checks, `model.py` the ranking, `site/check.js` the browser version of the checks.

## Data

Put these in `data_raw/`, all from [FinanceBench](https://github.com/patronus-ai/financebench) (Patronus AI, 2023):

- `financebench_open_source.jsonl`
- `results/`: the six files ending `inContext_reverse`, `oracle` or `oracle_reverse`
- `reports/`: the source reports as text, made with `pdftotext -layout`

FinanceBench is shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so this project is for non-commercial use. The page shows ten of its answers, plus one shortened example, with the checks added. The source reports are not included here.

The ten answers on the page are a random draw from the locked questions.

*Independent student prototype. Not affiliated with any company. Typeface: Instrument Sans (SIL Open Font License).*
