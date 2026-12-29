import json
import unittest
from pathlib import Path

import numpy as np

from followup_eval import REVIEW, calibrate, decide, extra, metrics, read_pilot


class FollowupTests(unittest.TestCase):
    def test_pilot_group_split(self):
        dev, test = read_pilot()
        self.assertEqual((18, 27), (len(dev), len(test)))
        self.assertFalse({r[0] for r in dev} & {r[0] for r in test})

    def test_frozen_rule(self):
        self.assertTrue(extra("휴대폰 교체도 안 했는데 타인이 암호를 재등록했어요"))
        self.assertTrue(extra("누군가 제 비밀번호를 변경했어요"))
        self.assertFalse(extra("타인이 암호를 재등록하지 않았어요"))
        self.assertFalse(extra("제가 암호를 변경했어요"))

    def test_review_only_overlay(self):
        records = [
            (0, "타인이 암호를 재등록했어요", "takeover", REVIEW),
            (0, "제가 암호를 재등록했어요", "normal", 3),
        ]
        probs = np.array([[0.05, 0.05, 0.05, 0.7, 0.05, 0.1]] * 2)
        np.testing.assert_array_equal(decide(probs, 0, records, 2), [5, 3])
        for guard in (0, 1, 2):
            np.testing.assert_array_equal(decide(probs, 1, records, guard), [5, 5])

    def test_budget_calibration(self):
        records = [(0, "송금 문의예요", "normal", 0), (1, "환불 문의예요", "normal", 2)]
        probs = np.array(
            [[0.8, 0.04, 0.04, 0.04, 0.04, 0.04], [0.1, 0.1, 0.5, 0.1, 0.1, 0.1]]
        )
        t = calibrate(probs, records, 0.5, 0)
        self.assertEqual(np.sum(decide(probs, t, records, 0) == REVIEW), 1)

    def test_metrics(self):
        records = [
            (0, "a", "scam", REVIEW),
            (1, "b", "normal", 0),
            (2, "c", "normal", 0),
            (3, "d", "outside", REVIEW),
        ]
        r = metrics(np.array([0, 1, 5, 5]), records)
        self.assertEqual(r["risk_miss"]["k"], 1)
        self.assertEqual(r["normal_wrong"], 1)
        self.assertEqual(r["normal_review"], 1)
        self.assertEqual(r["outside_auto"], 0)
        self.assertIsNone(r["by_type"]["takeover"]["rate"])

    def test_pilot_results_are_readable(self):
        stats = json.loads(Path("pilot-results.json").read_text(encoding="utf-8"))[
            "stats"
        ]
        known = {s for part in read_pilot() for _, s, _, _ in part}
        for row in stats:
            self.assertLessEqual(set(row["fail"]), known)
            self.assertEqual(len(row["fail"]), sum(row["misses"][:3]))
