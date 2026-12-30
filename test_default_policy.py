import json
import unittest
from pathlib import Path

import numpy as np
import torch

import evaluate_denial as e
import evaluate_recheck
from corpus import LABELS
from policy import REVIEW, denial, v03
from predict_v3 import GuardedRouter


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DefaultPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new = denial()
        cls.old = v03(torch.load(e.CHECKPOINT, weights_only=True))
        cls.sets = [
            (e.SCORES, e.RESULT, e.tests()),
            (
                evaluate_recheck.SCORES,
                evaluate_recheck.RESULT,
                evaluate_recheck.tests(),
            ),
        ]

    def test_shipped_policies_reproduce_every_recorded_decision(self):
        for scores, result, sets in self.sets:
            scores, result = load(scores)["scores"], load(result)["sets"]
            for name, dataset in sets.items():
                texts = [r[1] for r in dataset]
                for key, policy in (("chosen", self.new), ("current", self.old)):
                    with self.subTest(name=name, policy=key):
                        pred = policy.predict(texts, scores[name]["lora"])
                        self.assertEqual(
                            pred.tolist(), result[name][key]["predictions"]
                        )

    def test_single_requests_match_batches(self):
        scores = load(evaluate_recheck.SCORES)["scores"]["confirm3"]["lora"]
        texts = [r[1] for r in evaluate_recheck.tests()["confirm3"]][:60]
        batch = self.new.predict(texts, scores[:60])
        for text, p, want in zip(texts, scores, batch):
            risky = self.new.risky([text])[0]
            got = "review" if risky else self.new.classify(text, p)[0]
            self.assertEqual(got, LABELS[want])

    def test_risk_is_reviewed_before_the_model_runs(self):
        router = GuardedRouter.__new__(GuardedRouter)
        router.policy = self.new
        # No model is attached, so reaching it would raise AttributeError.
        self.assertEqual(
            router.route("이 이체는 제가 한 게 아니에요"), ("review", "risk")
        )

    def test_uncertain_requests_are_reviewed(self):
        flat = np.full(6, 1 / 6)
        policy = denial()
        policy.linear = None
        self.assertEqual(policy.classify("송금", flat), ("review", "uncertain"))
        self.assertEqual(policy.predict(["송금"], [flat]).tolist(), [REVIEW])
