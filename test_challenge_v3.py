import json
import unittest
from pathlib import Path

from challenge import cases
from challenge_v3 import RESULT, SCORES, analyze
from pairs import groups
from scenarios import norm
from snapshot import SnapshotMixin


class ChallengeV3(SnapshotMixin, unittest.TestCase):
    def setUp(self):
        self.stored = json.loads(Path(SCORES).read_text(encoding="utf-8"))

    def test_recorded_result(self):
        expected = json.loads(Path(RESULT).read_text(encoding="utf-8"))
        self.assertClose(analyze(self.stored), expected)
        self.assertEqual(expected["recorded_drift_of_80"], {"plain": 0, "guard": 0})

    def test_challenge_is_unseen(self):
        seen = {norm(s) for split in groups() for s, _ in split}
        self.assertFalse(seen & {norm(s) for _, s, _, _ in cases()})

    def test_stale_or_inconsistent_scores_fail(self):
        with self.assertRaisesRegex(ValueError, "stale"):
            analyze({**self.stored, "checkpoint": "0"})
        with self.assertRaisesRegex(ValueError, "differs"):
            analyze({**self.stored, "routed": ["review"] * 72})
