# Shared Judgement

**[Open the interactive page](https://oliviazhen.github.io/outreach/artificial-intelligence/shared-judgement/docs/)**

Three problems with running many small banks on one platform with shared AI, and a machine learning fix for each.

| Problem | Fix | Result on practice banks |
|---|---|---|
| The AI doesn't know when to ask a person | Learning to defer, with a hierarchical model | After 100 decisions it takes 56% of cases and gets 5% of them wrong. Copying other banks gets 13% wrong |
| Mistakes creep in at one bank, hidden by the average | Weekly change detection (CUSUM) for each bank | Caught in 6 weeks, not 13, from the same reviews |
| Small banks haven't met new scams | Federated learning beside each bank's own model | 42% of new scams caught, up from 5%. Known scams fall from 79% to 77% |

These are simulations. How people decide comes from 1,989 real mortgage applications, but how much banks differ, how mistakes creep in and what scams look like are assumptions.

## Run it

```
pip install -r requirements.txt
python ask.py && python drift.py && python fraud.py     # about two minutes
python demo.py && python build_page.py                  # rebuilds docs/index.html
python -m pytest tests -q
```

## Data

Boston mortgage applications, 1990 (Hunter and Walker, 1996), from the [`wooldridge`](https://pypi.org/project/wooldridge/) package. Applicant race and sex are in the data and are not used by the models. Fairness needs its own check before any real use.

*Independent student prototype. Not affiliated with any company. Typeface: IBM Plex Sans (SIL Open Font License).*
