"""Judge the same frozen recall policy again on confirm5. Run --score once.

The policy, the sign test and the three limits are those of evaluate_recall.py. The
limits are doubled because confirm5 has twice as many normal and out-of-scope requests.
If the current router misses fewer than MIN_MISSES, no result could pass: the outcome is
then "undecidable" instead of a failure. Any other missed limit is a failure.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import evaluate_recall as first
from audit_v02 import REVIEW, metrics
from challenge_v3 import CHECKPOINT, digest
from confirm4 import confirm4_cases
from confirm5 import confirm5_cases
from evaluate_denial import fingerprint
from scenarios import RISK
from select_recall import SELECTION

SCORES = "recall2-scores.json"
RESULT = "recall2-result.json"
MIN_MISSES = 6
MAX_LOST_NORMAL = 6  # of 120 normal requests: fewer routed correctly
MAX_MORE_WRONG = 2  # of 120 normal requests
MAX_MORE_OUTSIDE = 4  # of 120 out-of-scope requests


def checks(c, b, risk):
    return {
        "risk": bool(risk["gain"] > risk["loss"] and risk["p_two_sided"] < 0.05),
        "normal_correct": b["normal_correct"] >= c["normal_correct"] - MAX_LOST_NORMAL,
        "normal_wrong": b["normal_wrong"] <= c["normal_wrong"] + MAX_MORE_WRONG,
        "outside_auto": b["outside_auto"] <= c["outside_auto"] + MAX_MORE_OUTSIDE,
    }


def outcome(c, b, risk):
    if c["risk"]["miss"] < MIN_MISSES:
        return "undecidable"
    return "passed" if all(checks(c, b, risk).values()) else "failed"


def tests():
    """confirm5 decides. confirm4 only checks that the policy is still the same."""
    return {"confirm5": list(confirm5_cases()), "confirm4": list(confirm4_cases())}


def drift(stored, old):
    """Largest score change on confirm4 since the first evaluation."""
    a, b = (s["scores"]["confirm4"] for s in (stored, old))
    return max(
        float(np.abs(np.array(a[k][f]) - np.array(b[k][f])).max())
        for k in ("current", "chosen")
        for f in ("prob", "risk")
    )


def analyze(stored, selection, old, sets):
    if stored["inputs"] != fingerprint(sets) or stored["checkpoint"] != digest(
        CHECKPOINT
    ):
        raise ValueError("stale scores: rerun with --score")
    chosen = selection["candidates"][selection["chosen"]]
    names = "threshold", "risk_threshold", "review_threshold"
    if stored["cutoffs"]["chosen"] != [chosen[k] for k in names]:
        raise ValueError("scores do not match the selection")
    if stored["cutoffs"] != old["cutoffs"] or drift(stored, old) > 1e-3:
        raise ValueError("the policy changed since the first evaluation")
    dataset = sets["confirm5"]
    pred = {k: first.predict(stored, "confirm5", k) for k in ("current", "chosen")}
    result = {k: metrics(dataset, p) for k, p in pred.items()}
    danger = np.array([r[2] in RISK for r in dataset])
    caught = [(pred[k] == REVIEW)[danger] for k in ("current", "chosen")]
    result["risk_caught"] = first.compare(*caught, True)
    args = result["current"], result["chosen"], result["risk_caught"]
    return {**result, "checks": checks(*args), "outcome": outcome(*args)}


def power(gain, loss, n=450, runs=20000, seed=0):
    """Chance that n risk requests pass the sign test, given rates per request."""
    draws = np.random.default_rng(seed).multinomial(
        n, [gain, loss, 1 - gain - loss], runs
    )
    pairs, count = np.unique(draws[:, :2], axis=0, return_counts=True)
    won = [
        g > k and first.binomtest(int(g), int(g + k)).pvalue < 0.05 for g, k in pairs
    ]
    return float(count[won].sum() / runs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        text = json.dumps(first.score(tests())) + "\n"
        Path(SCORES).write_text(text, encoding="utf-8")
    stored, selection, old = (
        json.loads(Path(p).read_text(encoding="utf-8"))
        for p in (SCORES, SELECTION, first.SCORES)
    )
    result = analyze(stored, selection, old, tests())
    Path(RESULT).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    keys = "normal_correct", "normal_wrong", "normal_review", "outside_auto"
    for key in ("current", "chosen"):
        m = result[key]
        miss = {k: v["miss"] for k, v in m["by_type"].items()}
        print(key, {k: m[k] for k in keys}, "miss", m["risk"]["miss"], miss)
    print(result["risk_caught"], result["checks"], result["outcome"])


if __name__ == "__main__":
    main()
