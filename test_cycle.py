import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from cycle import BASE, eligible, rollback, status, validate, write_pointer
from pairs import groups
from precision import int8
from runtime_router import LiveRouter


class ReleaseTest(unittest.TestCase):
    def test_gate(self):
        old = {"correct": 10, "normal": 6, "miss": 1, "unique": 1, "general": 3}
        good = {"correct": 11, "normal": 6, "miss": 0, "unique": 3, "general": 5}
        self.assertTrue(eligible(old, good))
        for k, v in [
            ("correct", 10),
            ("normal", 5),
            ("miss", 1),
            ("general", 4),
            ("unique", 2),
        ]:
            self.assertFalse(eligible(old, {**good, k: v}))

    def test_reject(self):
        for bad in [[], [groups()[2][0]], [("가상", 8)], [("가상", 1), ("가 상", 2)]]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            live = LiveRouter(root, SimpleNamespace)
            path = shutil.copy(BASE, root / "candidate.pt")
            write_pointer(root, str(path), BASE)
            live.refresh()
            self.assertEqual(live.active, str(path))
            rollback(root)
            live.refresh()
            self.assertEqual(status(root)["active"], BASE)
            self.assertEqual(live.active, BASE)

    def test_int8(self):
        w = torch.linspace(-1, 1, 64)
        p, s = int8(w)
        self.assertLessEqual(float((w - p * s).abs().max()), 0.5 / 127 + 1e-6)
