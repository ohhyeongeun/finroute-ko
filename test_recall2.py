import copy
import unittest
from collections import Counter
from unittest.mock import patch

import cycle
import evaluate_recall as first
import evaluate_recall2 as e
from confirm5 import confirm5_cases
from corpus import data
from denial import DENIAL
from pairs import flatten, groups
from recall import RECALL
from scenarios import RISK, norm
from snapshot import SnapshotMixin
from test_recall import load


class Recall2(SnapshotMixin, unittest.TestCase):
    def test_recorded_result(self):
        files = load(e.SCORES), load(e.SELECTION), load(first.SCORES)
        result = e.analyze(*files, e.tests())
        self.assertClose(result, load(e.RESULT))
        self.assertEqual(result["outcome"], "passed")

    def test_changed_policy_is_rejected(self):
        stored = load(e.SCORES)
        bad = copy.deepcopy(stored)
        bad["scores"]["confirm4"]["chosen"]["risk"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "policy changed"):
            e.analyze(bad, load(e.SELECTION), load(first.SCORES), e.tests())

    def test_outcome(self):
        def group(correct=60, wrong=4, outside=18, miss=20):
            return {
                "normal_correct": correct,
                "normal_wrong": wrong,
                "outside_auto": outside,
                "risk": {"miss": miss},
            }

        won = {"gain": 15, "loss": 3, "p_two_sided": 0.008}
        lost = {"gain": 3, "loss": 15, "p_two_sided": 0.008}
        c = group()
        self.assertEqual(e.outcome(c, group(54, 6, 22), won), "passed")
        for b in (group(53), group(wrong=7), group(outside=23)):
            self.assertEqual(e.outcome(c, b, won), "failed")
        self.assertEqual(e.outcome(c, c, lost), "failed")
        self.assertEqual(e.outcome(group(miss=5), c, won), "undecidable")

    def test_size_was_chosen_for_power(self):
        self.assertLess(e.power(5 / 150, 1 / 150, 300), 0.6)
        self.assertGreater(e.power(5 / 150, 1 / 150, 450), 0.75)
        self.assertLess(e.power(0.02, 0.02), 0.05)

    def test_new_texts_are_separate_and_reserved(self):
        rows = list(confirm5_cases())
        self.assertEqual(
            Counter(r[2] for r in rows),
            {"normal": 120, "outside": 120, **dict.fromkeys(RISK, 150)},
        )
        fresh = {norm(r[1]) for r in rows}
        self.assertEqual(len(fresh), len(rows))
        self.assertLessEqual(fresh, cycle.reserved())
        with patch.object(cycle, "confirm5_cases", list):
            self.assertFalse(fresh & cycle.reserved())
        trained = [s for s, _ in groups()[0]] + [s for s, _ in data()[0]]
        trained += [s for s, _ in flatten([*DENIAL, *RECALL])]
        old, new = ([grams(s) for s in t] for t in (trained, fresh))
        self.assertLess(max(len(a & b) / len(a | b) for a in new for b in old), 0.4)


def grams(text):
    s = norm(text)
    return {s[i : i + 2] for i in range(len(s) - 1)}


if __name__ == "__main__":
    unittest.main()
