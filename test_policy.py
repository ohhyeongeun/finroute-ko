import json
import unittest
from pathlib import Path

from confirm import confirm_cases
from corpus import data
from cycle import reserved
from evaluate_policy import RESULT, SCORES, SELECTION, analyze
from pairs import groups
from scenarios import norm
from select_policy import training
from snapshot import SnapshotMixin


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Policy(SnapshotMixin, unittest.TestCase):
    def test_recorded_result(self):
        self.assertClose(analyze(load(SCORES), load(SELECTION)), load(RESULT))

    def test_failed_policy_is_recorded_as_failed(self):
        self.assertFalse(load(RESULT)["passed"])

    def test_confirmation_is_separate(self):
        new = [norm(s) for _, s, _, _ in confirm_cases()]
        self.assertEqual(len(new), len(set(new)))
        old = {norm(s) for g in (*groups(), *data()) for s, _ in g}
        self.assertFalse(old & set(new))
        self.assertLessEqual(set(new), reserved())

    def test_folds_keep_families_together(self):
        texts, family, risk = training()
        n = len(data()[0]) // 3
        for i in range(n):
            self.assertEqual(len({family[i + j * n] for j in range(3)}), 1)
            self.assertTrue(texts[i + n][0].endswith(texts[i][0]))
        self.assertTrue((family[-60::2] == family[-59::2]).all())
        self.assertEqual(sum(r is not None for r in risk), 100)
