import json
import unittest
from pathlib import Path

from general import prompts
from probe import EXTRA, questions
from scenarios import norm


class Checks(unittest.TestCase):
    def test_probe(self):
        self.assertEqual(len(EXTRA), 18)
        self.assertEqual(sorted(y for _, _, y in EXTRA), sorted(list(range(6)) * 3))
        self.assertEqual(len(set(map(norm, prompts() + questions(EXTRA)))), 36)

    def test_replay_baseline(self):
        report = json.loads(Path("retention-check.json").read_text(encoding="utf-8"))
        ref = json.loads(Path("retention.json").read_text(encoding="utf-8"))
        for key, old in [
            ("anchor", "general"),
            ("finance", "finance"),
            ("pairs", "pairs"),
        ]:
            self.assertEqual(report["7-0.0"][key]["pred"], ref["sft90"][old]["pred"])

    def test_distributed(self):
        results = json.loads(
            Path("hosted-distributed.json").read_text(encoding="utf-8")
        )
        self.assertEqual({r["engine"] for r in results}, {"fsdp", "deepspeed"})
        for r in results:
            self.assertEqual((r["world"], len(r["losses"]), r["samples"]), (2, 20, 244))
            self.assertLess(r["losses"][-1], r["losses"][0])
