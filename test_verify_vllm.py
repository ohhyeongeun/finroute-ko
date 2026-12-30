import json
import unittest
from pathlib import Path

import torch

from verify_vllm import write_cache


class VllmCheck(unittest.TestCase):
    def test_cache_layout(self):
        """Matches vLLM's (block, head, dim / 8, offset, 8) and (block, head, dim, offset)."""
        key, value = torch.rand(3, 2, 64), torch.rand(3, 2, 64)
        keys, values = torch.zeros(4, 2, 8, 16, 8), torch.zeros(4, 2, 64, 16)
        write_cache(key, value, keys, values, torch.tensor([[17, -1, 63]]), "auto")
        for row, block, offset in ((0, 1, 1), (2, 3, 15)):
            self.assertTrue(
                torch.equal(keys[block, :, :, offset].reshape(2, 64), key[row])
            )
            self.assertTrue(torch.equal(values[block, :, :, offset], value[row]))
        self.assertEqual(int((values != 0).any(2).any(1).sum()), 2)

    def test_recorded_run(self):
        r = json.loads(Path("vllm-result.json").read_text(encoding="utf-8"))
        self.assertEqual((r["matched"], r["n"], r["errors"]), (380, 380, []))
        self.assertEqual(sum(r["reasons"].values()), r["n"])


if __name__ == "__main__":
    unittest.main()
