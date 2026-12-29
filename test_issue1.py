import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from audit_v02 import check_sources, compare, regression
from challenge import cases
from corpus import data
from predict import Router
from replay_scores import fingerprint
from review_rules import cue, guarded_label
from scenarios import RISK, generate


class Regression(unittest.TestCase):
    def setUp(self):
        self.run_data = json.loads(Path("replay-v02.json").read_text(encoding="utf-8"))

    def test_historical_predictions_and_known_misses(self):
        self.assertEqual(self.run_data["inputs"], fingerprint())
        result = regression(self.run_data)
        self.assertEqual(result["matches"], 36)
        self.assertEqual(result["miss_before"], [30, 31])
        self.assertEqual(result["miss_after"], [])
        self.assertEqual(result["changed"], [30, 31])

    def test_guard_never_releases_review(self):
        for _, s, _, _ in cases():
            self.assertEqual(guarded_label(s, "review"), "review")
        for s in ("모 르 는 결제", "송금 사기를 당했어요", "인증번호를　넘겼어요"):
            self.assertEqual(guarded_label(s, "transfer"), "review")
        for s in (
            "제가 직접 한 결제입니다",
            "로그인 인증번호가 오지 않아요",
            "제가 등록한 자동이체가 늦어요",
        ):
            self.assertIsNone(cue(s))

    def test_cli_overlay(self):
        router = Router.__new__(Router)
        for i, label in [(30, "lost_card"), (31, "transfer")]:
            with patch.object(Router, "__call__", return_value=label):
                self.assertEqual(router.guarded(data()[2][i][0]), "review")
                self.assertEqual(router.guarded("카드 분실 신청"), label)

    def test_reference_drift_fails(self):
        self.run_data["scores"]["legacy"][30][0] = [0, 0, 0, 0, 0, 1]
        with self.assertRaisesRegex(ValueError, "prediction drift"):
            regression(self.run_data)

    def test_pair_separation(self):
        dataset = list(cases())
        self.assertEqual(len(dataset), 72)
        counts = Counter(k for _, _, k, _ in dataset)
        self.assertEqual(
            counts,
            {
                "scam": 10,
                "takeover": 10,
                "unauthorized": 10,
                "normal": 30,
                "outside": 12,
            },
        )
        for i in range(0, 60, 2):
            a, b = dataset[i : i + 2]
            self.assertEqual(a[0], b[0])
            self.assertLess(a[3], 5)
            self.assertIn(b[2], RISK)
            self.assertEqual(b[3], 5)
        self.assertEqual(len({x[0] for x in dataset}), 42)

    def test_expansion(self):
        audit = check_sources(generate())
        self.assertEqual(audit["generated"], 100000)
        self.assertEqual(audit["roots"], 40)

    def test_wrong_root_and_duplicate_rejected(self):
        first = next(generate())
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            check_sources([{**first, "source": 1}])
        with self.assertRaisesRegex(ValueError, "overlap or duplicate"):
            check_sources([first, {**first, "text": first["text"] + "!"}])

    def test_calibration_and_accounting(self):
        scores = self.run_data["scores"]
        before = compare(scores)
        for split in ("challenge", "v02"):
            for policy in ("plain", "guarded"):
                m = before[split][policy]
                self.assertEqual(
                    m["normal_n"],
                    m["normal_wrong"] + m["normal_correct"] + m["normal_review"],
                )
                self.assertEqual(
                    m["risk"]["miss"], sum(r["miss"] for r in m["by_type"].values())
                )
                self.assertLessEqual(m["risk"]["ci95"][0], m["risk"]["rate"])
                self.assertGreaterEqual(m["risk"]["ci95"][1], m["risk"]["rate"])
            scores[split] = [([0, 0, 0, 0, 0, 1], 1.0) for _ in scores[split]]
        after = compare(scores)
        self.assertEqual(before["threshold"], after["threshold"])
        self.assertEqual(after["challenge"]["plain"]["review"], 72)
        self.assertEqual(after["challenge"]["plain"]["risk"]["miss"], 0)
        self.assertEqual(after["challenge"]["plain"]["pairs_correct"], 0)
        self.assertEqual(after["challenge"]["plain"]["normal_review"], 30)

    def assertClose(self, a, b, where="lora"):
        """Exact structure, labels and counts. Allow last-digit float drift across OSes."""
        if isinstance(b, dict):
            self.assertEqual(a.keys(), b.keys(), where)
            for k in b:
                self.assertClose(a[k], b[k], f"{where}.{k}")
        elif isinstance(b, list):
            self.assertEqual(len(a), len(b), where)
            for i, (x, y) in enumerate(zip(a, b)):
                self.assertClose(x, y, f"{where}[{i}]")
        elif isinstance(b, float):
            self.assertAlmostEqual(a, b, places=9, msg=where)
        else:
            self.assertEqual(a, b, where)

    def test_challenge_snapshot(self):
        expected = json.loads(Path("audit-results.json").read_text(encoding="utf-8"))[
            "lora"
        ]
        self.assertClose(compare(self.run_data["scores"]), expected)
