"""Compare stored results across machines."""


class SnapshotMixin:
    def assertClose(self, a, b, where="result"):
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
