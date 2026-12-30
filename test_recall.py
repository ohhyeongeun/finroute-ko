import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import evaluate_recall as e
from confirm4 import confirm4_cases
from corpus import LABELS, data
from cycle import reserved
from denial import DENIAL
from pairs import flatten, groups
from policy import Policy
from recall import RECALL
from scenarios import RISK, norm
from snapshot import SnapshotMixin


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Fixed:
    def __init__(self, p):
        self.p = np.array([p])

    def predict_proba(self, texts):
        return np.repeat(self.p, len(texts), axis=0)


class Recall(SnapshotMixin, unittest.TestCase):
    def test_recorded_result(self):
        result = e.analyze(load(e.SCORES), load(e.SELECTION), e.tests())
        self.assertClose(result, load(e.RESULT))
        self.assertFalse(result["passed"])

    def test_rule_needed_more_misses_than_the_router_made(self):
        """Even a perfect result could not pass with five baseline misses."""
        miss = load(e.RESULT)["sets"]["confirm4"]["current"]["risk"]["miss"]
        best = e.compare(np.zeros(miss, bool), np.ones(miss, bool), True)
        self.assertGreater(best["p_two_sided"], e.P_VALUE)

    def test_selection_kept_its_margin(self):
        s = load(e.SELECTION)
        chosen, base = s["candidates"][s["chosen"]], s["baseline"]
        self.assertLessEqual(chosen["miss"], s["miss_ratio"] * base["miss"])
        self.assertGreaterEqual(chosen["normal_correct"], base["normal_correct"])

    def test_pass_rule(self):
        c = {"normal_correct": 30, "normal_wrong": 2, "outside_auto": 5}
        won = {"risk_caught": {"gain": 9, "loss": 1, "p_two_sided": 0.02}}
        self.assertTrue(e.passed(c, c, won))
        for key, value in (
            ("normal_correct", 26),
            ("normal_wrong", 4),
            ("outside_auto", 8),
        ):
            self.assertFalse(e.passed(c, {**c, key: value}, won))
        for risk in (
            {"gain": 4, "loss": 1, "p_two_sided": 0.375},
            {"gain": 1, "loss": 9, "p_two_sided": 0.02},
        ):
            self.assertFalse(e.passed(c, c, {"risk_caught": risk}))

    def test_review_threshold_agrees_in_both_paths(self):
        p = [0.45, 0.05, 0.05, 0.05, 0.05, 0.35]
        for cut, expected in ((1.01, "transfer"), (0.3, "review")):
            policy = Policy(0.2, 0.5, Fixed([0.9, 0.1]), review_threshold=cut)
            self.assertEqual(policy.classify("x", p)[0], expected)
            self.assertEqual(LABELS[policy.predict(["x"], [p])[0]], expected)

    def test_new_texts_are_separate_and_reserved(self):
        kinds = Counter(k for _, _, k, _ in confirm4_cases())
        self.assertEqual(
            kinds, {"normal": 60, "outside": 60, **dict.fromkeys(RISK, 50)}
        )
        fresh = [norm(s) for _, s, _, _ in confirm4_cases()]
        fresh += [norm(s) for s, _ in flatten(RECALL)]
        self.assertEqual(len(fresh), len(set(fresh)))
        old = {norm(s) for g in (*groups(), *data()) for s, _ in g}
        old |= {norm(s) for s, _ in flatten(DENIAL)}
        for name, dataset in e.tests().items():
            if name != "confirm4":
                old |= {norm(r[1]) for r in dataset}
        self.assertFalse(old & set(fresh))
        self.assertLessEqual(set(fresh), reserved())
