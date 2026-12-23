"""Second Look: which of an AI's answers should a manager check first?

1. Each answer goes through review.py, which checks figures, labels and sums against the source report.
2. A model learns from 100 questions how those checks relate to answers that people marked wrong.
3. It is tested on 50 questions set aside before the checks were written, and used once.

Run:  python model.py      (about two minutes)
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from review import Report, figures, review

RUNS = ["gpt-4-1106-preview_inContext_reverse", "claude-2_inContext_reverse", "gpt-4_oracle", "gpt-4-1106-preview_oracle", "gpt-4_oracle_reverse", "gpt-4-1106-preview_oracle_reverse"]
A = {r: {x["financebench_id"]: x for x in map(json.loads, open(f"data_raw/results/{r}.jsonl"))} for r in RUNS}
Q = {x["financebench_id"]: x for x in map(json.loads, open("data_raw/financebench_open_source.jsonl"))}
LOCKED = set(np.random.default_rng(2026).permutation(sorted(Q))[:50])
HEDGE = r"approximat|however|assum|not explicitly|unclear|estimate|cannot|not provided|appears|likely|may "
STOP = {w[:6] for w in "the a an of in and to for as is was were are from by with at on its it that this be which we our total fiscal year years ended end million billion usd company companys data information provided based amount net".split()}
SENTENCE = r"(?<=[a-z%)])\.\s|\n"
CHECKS = ["length", "missing", "bad_sum", "hedges", "n_figures", "yes_no", "calculation", "exact", "others", "worst_label", "mean_label"]
SHARES = [i / 20 for i in range(1, 21)]


def words(t: str) -> set:
    return {w[:6] for w in re.findall(r"[a-z]{3,}", t.lower())} - STOP


class Source(Report):
    """A report that also knows the words on each line, so a figure can be matched to its label."""

    def __init__(self, text: str):
        super().__init__(text)
        self.lines, above = {}, set()
        for line in text.split("\n"):
            here = words(line)
            for n in set(re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", line)):
                self.lines.setdefault(round(float(n.replace(",", "")), 4), []).append(here or above)
            above = here or above

    def labels(self, answer: str) -> list:
        """For each figure in the answer, how well the words around it match the line it came from (0 to 1)."""
        out = []
        for sentence in re.split(SENTENCE, answer):
            said = words(sentence)
            for raw, v, scale, pct in figures(sentence):
                if pct or v < 32:
                    continue
                tries = [v] + ([v * scale / k for k in (1e3, 1e6, 1e9)] if scale > 1 else [])
                found = [w for t in tries for w in self.lines.get(round(t, 4), [])]
                if found:
                    out.append((raw, max(len(w & said) / min(max(len(w), 1), 8) for w in found)))
        return out


def main_figures(s: str) -> set:
    parts = [p for p in re.split(SENTENCE, s) if figures(p)]
    return {f[1] for p in (parts[0], parts[-1]) for f in figures(p)} if parts else set()


def same(a: str, b: str) -> float:
    ya, yb = (re.match(r"\W*(yes|no)\b", z.lower()) for z in (a, b))
    if ya and yb:
        return float(ya.group(1) == yb.group(1))
    x, y = main_figures(a), main_figures(b)
    return float(any(abs(i - j) <= 0.006 * max(i, j, 0.01) for i in x for j in y)) if x and y else np.nan


SOURCES = {}


def source(doc: str) -> Source:
    if doc not in SOURCES:
        SOURCES[doc] = Source(open(f"data_raw/reports/{doc}.txt", errors="ignore").read())
    return SOURCES[doc]


def check(run: str, i: str) -> dict:
    s, q, src = str(A[run][i]["model_answer"]), Q[i]["question"], source(Q[i]["doc_name"])
    r = review(s, src)
    missing = [f for f in r["figures"] if f["page"] is None and not f["worked_out"] and not f["percent"]]
    labels = [x for _, x in src.labels(s)]
    votes = [v for o in RUNS if o != run and A[o][i]["label"] != "Refusal" and (v := same(s, str(A[o][i]["model_answer"]))) == v]
    return {"run": run, "id": i, "locked": i in LOCKED, "wrong": A[run][i]["label"] == "Incorrect Answer", "length": np.log(len(s)), "missing": min(len(missing), 3), "bad_sum": any(not x["ok"] for x in r["sums"]),
            "hedges": bool(re.search(HEDGE, s.lower())), "n_figures": np.log1p(len(r["figures"])), "yes_no": bool(re.match(r"\W*(is|are|does|do|has|have|did|was|were|would|can|among.*did)\b", q.lower())),
            "calculation": bool(re.search(r"ratio|margin|average|turnover|growth|cagr|days|percent|%|change|return on|ebitda|defined as", q.lower())), "exact": bool(re.search(r"usd|amount|answer in|how much", q.lower())),
            "others": np.mean(votes) if votes else 0.8, "worst_label": min(labels) if labels else 0.5, "mean_label": np.mean(labels) if labels else 0.5}


def found(score, wrong) -> list:
    w = np.asarray(wrong)[np.argsort(-np.asarray(score), kind="stable")]
    return [round(float(w[: int(round(q * len(w)))].sum() / w.sum()), 3) for q in SHARES]


def trail(run: str, i: str) -> dict:
    s, src = str(A[run][i]["model_answer"]).strip(), source(Q[i]["doc_name"])
    r, lab = review(s, src), {}
    for raw, x in src.labels(s):
        lab[raw] = min(x, lab.get(raw, 1))
    fig = {}
    for f in r["figures"]:
        v = float(re.sub(r"[^\d.]", "", f["figure"]) or 0)
        if v == 100 and not f["percent"]:                                                  # the 100 in "times 100"
            continue
        if f["page"] is None and v >= 1e6:                                                 # 400,000,000 may be printed as 400 million (shown on the page only, not used by the model)
            f["page"] = next((p for k in (1e3, 1e6, 1e9) if (p := src.values.get(round(v / k, 4)))), None)
        fig.setdefault(f["figure"], {"f": f["figure"], "page": f["page"], "worked": f["worked_out"], "pct": f["percent"], "label": None if f["figure"] not in lab else round(lab[f["figure"]], 2)})
    others = [A[o][i]["label"] for o in RUNS if o != run and A[o][i]["label"] != "Refusal"]
    return {"company": Q[i]["company"], "doc": Q[i]["doc_name"].replace("_", " "), "q": Q[i]["question"], "a": s, "figs": list(fig.values()), "sums": r["sums"], "truth": str(Q[i]["answer"]), "n_others": len(others)}


if __name__ == "__main__":
    d = pd.DataFrame([check(r, i) for r in RUNS for i in Q if A[r][i]["label"] != "Refusal"])
    learn, test = d[~d["locked"]].reset_index(drop=True), d[d["locked"]].reset_index(drop=True)
    assert not set(learn["id"]) & set(test["id"]) and test["id"].nunique() == 50
    model = RandomForestClassifier(500, min_samples_leaf=12, random_state=0).fit(learn[CHECKS].astype(float), learn["wrong"])
    test["risk"] = model.predict_proba(test[CHECKS].astype(float))[:, 1]
    rng, by = np.random.default_rng(0), {i: g.index.to_numpy() for i, g in test.groupby("id")}
    boot, ahead = [], []
    for _ in range(1000):
        k = np.concatenate([by[i] for i in rng.choice(list(by), len(by))])
        w = test["wrong"].to_numpy()[k]
        a, b = found(test["risk"].to_numpy()[k], w), found(test["length"].to_numpy()[k], w)
        boot.append(a), ahead.append(a[5] - b[5])
    ids, cv = np.array(sorted(learn["id"].unique())), np.zeros(len(learn))                    # practice score, for comparison
    for s in range(5):
        fold = learn["id"].map(dict(zip(np.random.default_rng(s).permutation(ids), np.arange(len(ids)) % 5))).to_numpy()
        for k in range(5):
            m = RandomForestClassifier(200, min_samples_leaf=12, random_state=0).fit(learn[CHECKS].astype(float)[fold != k], learn["wrong"][fold != k])
            cv[fold == k] += m.predict_proba(learn[CHECKS].astype(float)[fold == k])[:, 1] / 5
    rate = lambda m: {"wrong": round(float(d["wrong"][m].mean()) * 100), "n": int(m.sum())}
    has = d["worst_label"] != 0.5
    one = test[test["run"] == RUNS[0]].copy()                                                  # the page's inbox: one AI, answers from the locked questions
    one = one.sample(10, random_state=0)
    cut = np.quantile(model.predict_proba(learn[CHECKS].astype(float))[:, 1], [0.6, 0.8])
    inbox = [{**trail(x["run"], x["id"]), "wrong": bool(x["wrong"]), "risk": round(float(x["risk"]), 3), "others": round(float(x["others"]), 2), "hedges": bool(x["hedges"])} for _, x in one.iterrows()]
    out = {"answers": len(d), "tested": len(test), "mistakes": int(test["wrong"].sum()), "shares": SHARES, "found": found(test["risk"], test["wrong"]), "length": found(test["length"], test["wrong"]), "band": np.quantile(boot, [0.05, 0.95], axis=0).round(3).T.tolist(), "ahead": [round(float(x), 3) for x in np.quantile(ahead, [0.05, 0.95])],
           "auc": round(roc_auc_score(test["wrong"], test["risk"]), 3), "auc_length": round(roc_auc_score(test["wrong"], test["length"]), 3), "practice": found(cv, learn["wrong"])[5], "practice_length": found(learn["length"], learn["wrong"])[5],
           "signs": {"label_bad": rate(has & (d["worst_label"] <= 0.01)), "label_ok": rate(has & (d["worst_label"] > 0.5)), "missing": rate(d["missing"] >= 2), "none_missing": rate(d["missing"] == 0), "others_split": rate(d["others"] <= 0.34), "others_same": rate(d["others"] == 1), "bad_sum": rate(d["bad_sum"])}, "inbox": inbox}
    d.to_csv("outputs/checks.csv", index=False), test.to_csv("outputs/locked.csv", index=False)
    json.dump(out, open("outputs/model.json", "w"), indent=1, ensure_ascii=False)
    print({k: v for k, v in out.items() if k not in ("inbox", "band", "shares")})
    for x in sorted(inbox, key=lambda x: -x["risk"]):
        print(x["risk"], x["wrong"], x["company"], "|", x["q"][:110], "|", len(x["a"]), "|", [(f["f"], f["page"], f["label"]) for f in x["figs"]][:6], x["sums"][:2], x["others"], x["truth"][:80])
