# When signals move together, should you worry?

**Investors watch for trades that have become crowded. When related signals start moving as one, do losses follow?**

[Interactive page](https://oliviazhen.github.io/outreach/investment-management/factor-crowding/docs/) · [Read the paper](docs/report.pdf)

Daily returns of 153 share signals in Australia, in 13 groups such as value and momentum. A group counts as tight when its signals are moving together more than in 80% of its own past. Results run from 1996 to 2025.

## Results

| 2008 to 2025, next six months | After loose months | Normal | Tight |
| --- | --- | --- | --- |
| Very poor outcome | 10.1% | 11.0% | 11.8% |
| Average return, % a month | -0.01 | 0.14 | 0.25 |
| Size of monthly swings, % | 1.40 | 1.51 | 1.95 |

- **No sign of losses.** Returns after tight months were no lower (t = 1.2), and very poor outcomes were about as common.
- **A rougher ride.** Swings were clearly larger afterwards (t = 5.2), even allowing for how much the group was already swinging (t = 3.1).
- **The warning can go either way.** Value was tight before its fall in 2019 and 2020, and tighter still before its strong run in 2021 and 2022.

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
| 1 | `1_cleaning.py` | Arranges the signals into daily and monthly tables |
| 2 | `2_comovement.py` | Measures how tightly each group moves together |
| 3 | `3_results.py` | Compares what followed tight, normal and loose months |
| 4 | `4_cases.py` | The examples on the page, and where each group stood in December 2025 |

`rules.json` holds every choice made. The paper is in `report/template.tex`, and `build_site.py` fills in its numbers from `outputs/`.

## Limits

- Moving together is an indirect sign of crowding. Data on holdings or short sales would be more direct.
- The definitions are simple, but were written down after a first look at the data.
- There have been few severe losses since 2008, so a rare danger could be missed.

*Independent student project. Source: Jensen, Kelly and Pedersen, Global Factor Data, Australia (CC BY-NC 4.0). Not affiliated with any company. Not investment advice.*
