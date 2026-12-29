import unittest

import numpy as np

from corpus import data
from evaluate_v2 import calibrate, decide
from scenarios import RISK, audit, norm, rows
from snapshot import SnapshotMixin


class SafetyTests(SnapshotMixin, unittest.TestCase):
    def test_unique(self):
        audit()
        legacy = {norm(s) for split in data() for s, _ in split}
        self.assertFalse(legacy & {norm(s) for i in (1, 2) for s, _, _ in rows(i)})

    def test_scope(self):
        self.assertEqual([len(rows(i)) for i in range(3)], [40, 20, 50])
        self.assertEqual(sum(k in RISK for _, k, _ in rows(2)), 15)
        for _, group, label in rows(2):
            if group in RISK:
                self.assertEqual(label, 5)

    def test_budget(self):
        p = np.array(
            [
                [0.6, 0.4, 0, 0, 0, 0],
                [0.9, 0.1, 0, 0, 0, 0],
                [0.8, 0.2, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 1],
            ]
        )
        self.assertEqual(decide(p, calibrate(p)).tolist(), [5, 0, 0, 5])

    def test_recorded(self):
        import json

        from evaluate_v2 import evaluate

        with (
            open("scores.json", encoding="utf-8") as f,
            open("benchmark.json", encoding="utf-8") as b,
        ):
            self.assertClose(evaluate(json.load(f)), json.load(b)["lora"])
