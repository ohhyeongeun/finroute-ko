import json
import unittest
from pathlib import Path

import evaluate_denial as e
from challenge import cases
from confirm3 import BANKING, GENERAL, confirm3_cases
from corpus import data
from cycle import reserved
from denial import DENIAL
from evaluate_recheck import RESULT, SCORES, analyze
from followup_eval import texts as followup_texts
from pairs import flatten, groups
from scenarios import norm
from snapshot import SnapshotMixin


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Recheck(SnapshotMixin, unittest.TestCase):
    def test_recorded_result(self):
        result = analyze(load(SCORES), load(e.SELECTION))
        self.assertClose(result, load(RESULT))
        self.assertTrue(result["passed"])

    def test_pass_rule_rejects_each_regression(self):
        c = load(RESULT)["sets"]["confirm3"]["current"]
        good = {**c, "normal_review": c["normal_review"] - 1}
        self.assertTrue(e.passed(c, good))
        self.assertFalse(e.passed(c, c))
        for key in ("normal_wrong", "outside_auto"):
            self.assertFalse(e.passed(c, {**good, key: c[key] + 1}))
        risk = {**c["risk"], "miss": c["risk"]["miss"] + 1}
        self.assertFalse(e.passed(c, {**good, "risk": risk}))

    def test_new_texts_are_separate_and_reserved(self):
        texts = [norm(s) for _, s, _, _ in confirm3_cases()]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual((len(BANKING), len(GENERAL)), (60, 60))
        old = {norm(s) for g in (*groups(), *data()) for s, _ in g}
        old |= {norm(r[1]) for d in e.tests().values() for r in d}
        old |= {norm(s) for _, s, _, _ in cases()}
        old |= {norm(s) for s, _ in flatten(DENIAL)}
        old |= {norm(s) for s in followup_texts()}
        self.assertFalse(old & set(texts))
        self.assertLessEqual(set(texts), reserved())
