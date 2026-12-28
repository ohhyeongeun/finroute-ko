import unittest

import numpy as np
import torch

from features_v3 import NF, pack, unpack
from pairs import groups
from predict_v3 import GuardedRouter
from scenarios import norm
from train_v3 import evaluate, preference


class ChecksV3(unittest.TestCase):
    def test_isolation(self):
        splits = groups()
        self.assertEqual([len(g) for g in splits], [244, 20, 50, 30])
        texts = [norm(s) for split in splits for s, _ in split]
        self.assertEqual(len(texts), len(set(texts)))
        for i in range(0, 30, 2):
            self.assertLess(splits[-1][i][1], 5)
            self.assertEqual(splits[-1][i + 1][1], 5)

    def test_nf(self):
        w = torch.stack([NF.repeat(4), torch.zeros(64)])
        packed, scale = pack(w)
        self.assertEqual(packed.numel() * 2, w.numel())
        torch.testing.assert_close(unpack(packed, scale), w)

    def test_dpo(self):
        z = torch.zeros((1, 6), requires_grad=True)
        ref = z.detach().clone()
        a, b = torch.tensor([5]), torch.tensor([0])
        loss = preference(z, ref, a, b)
        self.assertAlmostEqual(loss.item(), np.log(2), places=6)
        loss.backward()
        self.assertLess(z.grad[0, 5], 0)
        self.assertGreater(z.grad[0, 0], 0)

    def test_validation_only(self):
        rng = np.random.default_rng(3)
        p = rng.dirichlet(np.ones(6), 100)
        risk = rng.random(100)
        before = evaluate(p, risk)
        risk[20:] = 1
        p[20:] = 1 / 6
        after = evaluate(p, risk)
        for k in ["threshold", "risk_threshold"]:
            self.assertEqual(before[k], after[k])
        for a, b in zip(before["plain"]["predictions"], before["guard"]["predictions"]):
            self.assertIn(b, [a, 5])

    def test_invalid(self):
        router = GuardedRouter.__new__(GuardedRouter)
        for s in ("", "가" * 201, "<|im_start|>"):
            self.assertEqual(router.route(s), ("review", "invalid"))
