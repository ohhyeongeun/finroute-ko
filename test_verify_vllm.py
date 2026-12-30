import json
import unittest
from pathlib import Path

import torch

from evaluate_normal import tests
from verify_vllm import RUNS, records, write_cache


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

    def test_recorded_run_of_the_default_policy(self):
        """The two differences sit on the cutoff, within the CPU/GPU score drift."""
        r = json.loads(Path("vllm-normal-result.json").read_text(encoding="utf-8"))
        self.assertEqual((r["matched"], r["n"]), (1498, 1500))
        stored = json.loads(Path("normal-scores.json").read_text(encoding="utf-8"))
        cutoff = stored["cutoffs"]["chosen"][0]
        top = {
            row[1]: max(p)
            for name, cases in tests().items()
            for row, p in zip(cases, stored["scores"][name]["chosen"]["prob"])
        }
        self.assertEqual(len(r["errors"]), 2)
        for e in r["errors"]:
            self.assertEqual((e["got"], e["reason"]), ("review", "uncertain"))
            # The policy averages the LoRA score with TF-IDF, which halves the drift.
            drift = e["probability_delta"] / 2
            self.assertLess(top[e["text"]] - cutoff, drift)

    def test_every_run_has_complete_records(self):
        for name, n in (("normal", 1500), ("denial", 380)):
            texts, want, scores = records(RUNS[name][2])
            self.assertEqual((len(texts), len(want), len(scores)), (n, n, n))


if __name__ == "__main__":
    unittest.main()
