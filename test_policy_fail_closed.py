import unittest

import numpy as np

from policy import Policy


class FixedModel:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, texts):
        return self.p


class FailClosed(unittest.TestCase):
    def setUp(self):
        self.safe = [[0.9, 0.1]]
        self.valid = [[0.9, 0.02, 0.02, 0.02, 0.02, 0.02]]

    def test_invalid_thresholds(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.1, True, "0.5"):
            for field in ("threshold", "risk_threshold"):
                with self.subTest(bad=bad, field=field):
                    args = {"threshold": 0.5, "risk_threshold": 0.6}
                    args[field] = bad
                    with self.assertRaises(ValueError):
                        Policy(**args, guard=FixedModel(self.safe))

    def test_invalid_guard(self):
        for bad in ([[float("nan"), 0.1]], [[-0.1, 1.1]], [[0.1, 0.1]], [[1]], [[0.9, 0.1]] * 2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Policy(0.5, 0.6, FixedModel(bad)).risky(["synthetic"])

    def test_invalid_model_and_blend(self):
        for bad in ([[float("nan")] * 6], [[float("inf")] * 6], [[-0.1, 1.1, 0, 0, 0, 0]], [[0.1] * 6], [[1]], self.valid * 2):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Policy(0.5, 0.6, FixedModel(self.safe)).predict(["synthetic"], bad)
                with self.assertRaises(ValueError):
                    Policy(0.5, 0.6, FixedModel(self.safe), FixedModel(bad)).predict(["synthetic"], self.valid)

    def test_corruption_after_init(self):
        policy = Policy(0.5, 0.6, FixedModel(self.safe))
        policy.threshold = np.nan
        with self.assertRaises(ValueError):
            policy.classify("synthetic", self.valid[0])
        policy.risk_threshold = np.nan
        with self.assertRaises(ValueError):
            policy.risky(["synthetic"])
