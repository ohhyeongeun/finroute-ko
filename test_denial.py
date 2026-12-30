import json
import unittest
from pathlib import Path

from challenge import cases
from confirm import confirm_cases
from confirm2 import confirm2_cases
from corpus import data
from cycle import reserved
from denial import DENIAL
from evaluate_denial import RESULT, SCORES, SELECTION, analyze, tests
from followup_eval import texts as followup_texts
from pairs import flatten, groups
from scenarios import norm
from snapshot import SnapshotMixin


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Denial(SnapshotMixin, unittest.TestCase):
    def test_recorded_result(self):
        self.assertClose(
            analyze(load(SCORES), load(SELECTION), tests(), "confirm2"), load(RESULT)
        )

    def test_failed_policy_is_recorded_as_failed(self):
        self.assertFalse(load(RESULT)["passed"])

    def test_selection_kept_its_margin(self):
        s = load(SELECTION)
        chosen, base = s["candidates"][s["chosen"]], s["baseline"]
        self.assertLessEqual(chosen["miss"], s["miss_ratio"] * base["miss"])
        self.assertLess(chosen["normal_review"], base["normal_review"])

    def test_new_texts_are_separate_and_reserved(self):
        fresh = [norm(s) for _, s, _, _ in confirm2_cases()]
        extra = [norm(s) for s, _ in flatten(DENIAL)]
        new = set(fresh + extra)
        self.assertEqual(len(new), len(fresh) + len(extra))
        old = {norm(s) for g in (*groups(), *data()) for s, _ in g}
        old |= {norm(s) for _, s, _, _ in (*cases(), *confirm_cases())}
        old |= {norm(s) for s in followup_texts()}
        self.assertFalse(old & new)
        self.assertLessEqual(new, reserved())
