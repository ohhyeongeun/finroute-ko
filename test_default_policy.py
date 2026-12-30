import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import cycle
import engine
import evaluate_denial as e
import evaluate_recall
import evaluate_recheck
from backbone import REV
from corpus import LABELS
from policy import REVIEW, denial, recall, v03
from predict_v3 import GuardedRouter


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DefaultPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.default = recall()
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

    def test_default_reproduces_its_recorded_decisions(self):
        recorded = load(evaluate_recall.RESULT)["sets"]
        for name, path in (
            ("confirm2", e.SCORES),
            ("confirm3", evaluate_recheck.SCORES),
        ):
            texts = [r[1] for r in evaluate_recall.tests()[name]]
            pred = self.default.predict(texts, load(path)["scores"][name]["lora"])
            self.assertEqual(pred.tolist(), recorded[name]["chosen"]["predictions"])

    def test_every_route_uses_the_same_default(self):
        self.assertIs(cycle.recall, recall)
        self.assertEqual(engine.VllmRouter.__init__.__defaults__, (recall,))
        parts = "Adapter", "Backbone", "v03"
        saved = {"mode": "fp", "revision": REV, "state": {}}
        with (
            patch.multiple("predict_v3", **{k: MagicMock() for k in parts}),
            patch("predict_v3.recall") as default,
            patch("predict_v3.torch.load", return_value=saved),
        ):
            self.assertIs(GuardedRouter().policy, default())
            self.assertIsNot(GuardedRouter(method="sft60").policy, default())

    def test_single_requests_match_batches(self):
        scores = load(evaluate_recheck.SCORES)["scores"]["confirm3"]["lora"]
        texts = [r[1] for r in evaluate_recheck.tests()["confirm3"]][:60]
        batch = self.default.predict(texts, scores[:60])
        for text, p, want in zip(texts, scores, batch):
            risky = self.default.risky([text])[0]
            got = "review" if risky else self.default.classify(text, p)[0]
            self.assertEqual(got, LABELS[want])

    def test_risk_is_reviewed_before_the_model_runs(self):
        router = GuardedRouter.__new__(GuardedRouter)
        router.policy = self.default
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
