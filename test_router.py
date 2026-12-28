import unittest

import torch

from corpus import data
from experiment import Adapter, choose, route
from predict import Router


class Checks(unittest.TestCase):
    def test_split(self):
        train, val, test = data()
        self.assertEqual([len(train), len(val), len(test)], [144, 18, 36])
        texts = ["".join(s.split()) for s, _ in train + val + test]
        self.assertEqual(len(set(texts)), len(texts))
        for group in train, val, test:
            self.assertEqual({i for _, i in group}, set(range(6)))

    def test_merge(self):
        a = Adapter()
        h = torch.randn(2, 896)
        x = torch.randn(2, 4864)
        torch.testing.assert_close(a(x, h), h)
        torch.nn.init.normal_(a.b.weight, std=0.01)
        torch.testing.assert_close(
            a(x, h), h + x @ (a.b.weight @ a.a.weight).T, atol=1e-5, rtol=1e-5
        )

    def test_gate(self):
        p = torch.tensor([[0.6, 0.4, 0, 0, 0, 0], [0.9, 0.1, 0, 0, 0, 0]])
        y = torch.tensor([5, 0])
        self.assertEqual(route(p, choose(p, y)).tolist(), [5, 0])

    def test_input(self):
        for s in (" ", "가" * 201, "<|im_start|>"):
            self.assertEqual(Router.__new__(Router)(s), "review")
