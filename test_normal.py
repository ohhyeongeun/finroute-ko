import copy
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cycle
import engine
import evaluate_normal as e
from confirm6 import confirm6_cases
from denial import DENIAL
from everyday import EVERYDAY
from pairs import flatten, groups
from policy import normal, recall
from recall import RECALL
from scenarios import RISK, norm
from snapshot import SnapshotMixin
from test_recall import load
from test_recall2 import grams


class Normal(SnapshotMixin, unittest.TestCase):
    def test_recorded_result(self):
        result = e.analyze(load(e.SCORES), load(e.SELECTION), e.tests())
        self.assertClose(result, load(e.RESULT))
        self.assertTrue(result["passed"])

    def test_wrong_adapter_or_cutoffs_are_rejected(self):
        for path in ("checkpoints", "cutoffs"):
            bad = copy.deepcopy(load(e.SCORES))
            bad[path]["chosen"] = bad[path]["current"]
            with self.assertRaises(ValueError):
                e.analyze(bad, load(e.SELECTION), e.tests())

    def test_pass_rule(self):
        def group(wrong=7, outside=12, miss=4):
            return {
                "normal_wrong": wrong,
                "outside_auto": outside,
                "risk": {"miss": miss},
            }

        won = {"gain": 20, "loss": 5, "p_two_sided": 0.004}
        c = group()
        self.assertTrue(all(e.checks(c, group(11, 16, 6), won).values()))
        for b in (group(wrong=12), group(outside=17), group(miss=7)):
            self.assertFalse(all(e.checks(c, b, won).values()))
        for change in ({"gain": 5, "loss": 20}, {"p_two_sided": 0.06}):
            self.assertFalse(e.checks(c, c, {**won, **change})["normal_correct"])

    def test_selection_did_not_trade_risk(self):
        s = load(e.SELECTION)
        chosen = s["candidates"][s["chosen"]]
        for got, base in (
            (chosen, s["baseline"]),
            (chosen["original"], s["baseline_original"]),
        ):
            for key in ("miss", "normal_wrong", "outside_auto"):
                self.assertLessEqual(got[key], base[key])

    def test_new_texts_are_separate_and_reserved(self):
        rows = list(confirm6_cases())
        self.assertEqual(
            Counter(r[2] for r in rows),
            {"normal": 200, "outside": 100, **dict.fromkeys(RISK, 80)},
        )
        fresh = {norm(r[1]) for r in rows}
        extra = {norm(s) for s, _ in EVERYDAY}
        self.assertEqual((len(fresh), len(extra)), (len(rows), len(EVERYDAY)))
        self.assertLessEqual(fresh | extra, cycle.reserved())
        with (
            patch.object(cycle, "confirm6_cases", list),
            patch.object(cycle, "EVERYDAY", []),
        ):
            self.assertFalse((fresh | extra) & cycle.reserved())
        trained = [s for s, _ in groups()[0] + flatten([*DENIAL, *RECALL]) + EVERYDAY]
        old, new = ([grams(s) for s in t] for t in (trained, fresh))
        self.assertLess(max(len(a & b) / len(a | b) for a in new for b in old), 0.4)

    def test_older_adapters_are_not_mixed_with_the_default_policy(self):
        cycle.load(cycle.BASE)
        with self.assertRaisesRegex(ValueError, "predates"):
            cycle.load(engine.OLD_ADAPTER)
        with tempfile.TemporaryDirectory() as d:
            marker = Path(d) / "adapter.txt"
            with patch.object(engine, "MARKER", marker):
                self.assertRaises(ValueError, engine.check_merged, normal)
                marker.write_text(engine.OLD_ADAPTER, encoding="utf-8")
                self.assertRaises(ValueError, engine.check_merged, normal)
                engine.check_merged(recall)


if __name__ == "__main__":
    unittest.main()
