"""Checks on the results.   python -m pytest tests -q   (run from the project folder)"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import ask  # noqa: E402
import drift  # noqa: E402
import fraud  # noqa: E402
from banks import BASE, Y, Z, fit, sigmoid  # noqa: E402

A, R, F, D = (json.load(open(f"outputs/{k}.json")) for k in ("ask", "drift", "fraud", "demo"))


def test_the_fit_matches_a_standard_library():
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=10, fit_intercept=False, max_iter=1000, tol=1e-8).fit(Z, Y)
    assert np.abs(m.coef_[0] - BASE).max() < 0.01 and abs(sigmoid(Z @ BASE).mean() - Y.mean()) < 0.01


def test_the_ai_stays_near_its_limit():
    assert all(w <= 0.052 for w in A["wrong"]) and A["copy"] > 2 * max(A["wrong"])


def test_the_new_bank_is_never_used_to_set_the_limit():
    a, b = ask.world(5), ask.world(5)
    assert a == b and len(a["act"]) == len(ask.SEEN)


def test_both_checks_raise_similar_false_alarms():
    assert abs(R["false_alarm"][0] - R["false_alarm"][1]) < 0.02
    flat = np.full((drift.BANKS, drift.START + drift.WEEKS), 1)
    assert drift.running(flat).max() < R["limit"]


def test_averaging_identical_banks_changes_nothing():
    w = fraud.start(np.random.default_rng(0))
    assert all(np.allclose(np.mean([a, a, a], 0), a) for a in w)


def test_the_page_example_is_typical():
    n = D["ask"]["cells"][4]
    assert abs((200 - n.count("p")) / 200 - A["act"][4]) < 0.1 and abs(D["ask"]["copy"].count("x") / 200 - A["copy"]) < 0.03 and [D["drift"]["caught"], D["drift"]["quarter"]] == [round(w) for w in R["weeks"]]
