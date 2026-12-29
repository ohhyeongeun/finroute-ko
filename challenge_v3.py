"""Score the shipped v0.3 router on the issue #1 challenge. Synthetic inputs only.

Run with --score to call the real model. Without it, recompute from stored scores.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_v02 import REVIEW, metrics
from challenge import cases
from corpus import LABELS
from evaluate_v2 import decide
from pairs import TEST, flatten
from review_rules import guarded_label
from scenarios import rows

CHECKPOINT = "fp_sft90.pt"
SCORES = "challenge-v3-scores.json"
RESULT = "challenge-v3.json"


def datasets():
    return {
        "v02": [(str(i), *row) for i, row in enumerate(rows(2))],
        "pairs": [
            (f"pair-{i // 2:02d}", s, "normal" if y != REVIEW else "scam", y)
            for i, (s, y) in enumerate(flatten(TEST))
        ],
        "challenge": list(cases()),
    }


def fingerprint():
    texts = {k: [r[1] for r in d] for k, d in datasets().items()}
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score():
    import torch

    from backbone import REV, logits
    from predict_v3 import GuardedRouter

    router = GuardedRouter(policy="v03")
    n = router.net
    out = {
        "inputs": fingerprint(),
        "checkpoint": digest(CHECKPOINT),
        "revision": REV,
        "threshold": router.policy.threshold,
        "risk_threshold": router.policy.risk_threshold,
        "scores": {},
    }
    with torch.no_grad():
        for key, dataset in datasets().items():
            out["scores"][key] = []
            for _, s, _, _ in dataset:
                z = logits(router.adapter(*n.features([s])), n.scale, n.head, n.eps)
                p = z.softmax(1)[0].tolist()
                out["scores"][key].append(
                    [p, float(router.policy.guard.predict_proba([s])[0, 1])]
                )
            print(key, len(dataset), flush=True)
    # Route the challenge end to end as an independent check of the replay below.
    out["routed"] = [router.route(s)[0] for _, s, _, _ in cases()]
    return out


def policies(stored, key):
    dataset = datasets()[key]
    prob = np.array([p for p, _ in stored["scores"][key]])
    risk = np.array([r for _, r in stored["scores"][key]])
    plain = decide(prob, stored["threshold"])
    guard = np.where(risk >= stored["risk_threshold"], REVIEW, plain)
    rules = np.array(
        [
            LABELS.index(guarded_label(s, LABELS[p]))
            for (_, s, _, _), p in zip(dataset, guard, strict=True)
        ]
    )
    return {"plain": plain, "guard": guard, "guard_rules": rules}


def matched_v02(reviews):
    """v0.2 LoRA with its cutoff raised to at least the same challenge review count.

    Diagnostic only: this cutoff is chosen on the test sentences.
    """
    replay = json.loads(Path("replay-v02.json").read_text(encoding="utf-8"))
    prob = np.array([p for p, _ in replay["scores"]["challenge"]])
    for t in sorted([0.0, *np.nextafter(prob.max(1), np.inf)]):
        pred = decide(prob, t)
        if (pred == REVIEW).sum() >= reviews:
            return metrics(list(cases()), pred)


def analyze(stored):
    if stored["inputs"] != fingerprint() or stored["checkpoint"] != digest(CHECKPOINT):
        raise ValueError("stale scores: rerun with --score")
    pred = {k: policies(stored, k) for k in datasets()}
    if [LABELS[p] for p in pred["challenge"]["guard"]] != stored["routed"]:
        raise ValueError("replay differs from the router")
    # The stored v0.3 report covers the same checkpoint on the two older test sets.
    recorded = json.loads(Path("v3.json").read_text(encoding="utf-8"))["fp_7"]["sft90"]
    drift = {}
    for name in ("plain", "guard"):
        now = [*pred["v02"][name].tolist(), *pred["pairs"][name].tolist()]
        drift[name] = sum(
            a != b for a, b in zip(now, recorded[name]["predictions"], strict=True)
        )
    challenge = {
        k: metrics(datasets()["challenge"], p) for k, p in pred["challenge"].items()
    }
    return {
        "threshold": stored["threshold"],
        "risk_threshold": stored["risk_threshold"],
        "recorded_drift_of_80": drift,
        "challenge": challenge,
        "v02_lora_matched_review": {
            k: matched_v02(challenge[k]["review"]) for k in ("plain", "guard")
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        Path(SCORES).write_text(json.dumps(score()) + "\n", encoding="utf-8")
    result = analyze(json.loads(Path(SCORES).read_text(encoding="utf-8")))
    Path(RESULT).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("drift", result["recorded_drift_of_80"])
    rows_ = {**result["challenge"]}
    rows_.update({f"v02@{k}": v for k, v in result["v02_lora_matched_review"].items()})
    for name, m in rows_.items():
        keep = (
            "review",
            "normal_correct",
            "normal_wrong",
            "normal_review",
            "outside_auto",
            "pairs_correct",
        )
        print(
            name,
            "miss",
            m["risk"]["miss"],
            {k: m[k] for k in keep},
            {k: v["miss"] for k, v in m["by_type"].items()},
        )


if __name__ == "__main__":
    main()
