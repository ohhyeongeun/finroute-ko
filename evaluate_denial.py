"""Evaluate the frozen denial-guard choice. Run --score once, after selection.

Pass rule, fixed before scoring: on the second confirmation set the chosen policy must
send fewer normal requests to review than the current router, with no more missed risk,
no more misrouted normal requests and no more automated out-of-scope requests.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import evaluate_policy
from audit_v02 import REVIEW, metrics
from challenge_v3 import CHECKPOINT, digest
from confirm2 import confirm2_cases
from scenarios import RISK

SCORES = "denial-scores.json"
RESULT = "denial-result.json"
SELECTION = "denial-selection.json"


def tests():
    return {**evaluate_policy.tests(), "confirm2": list(confirm2_cases())}


def fingerprint(sets):
    texts = {k: [r[1] for r in d] for k, d in sets.items()}
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def score(sets):
    import torch

    from backbone import REV, logits
    from denial import DENIAL
    from experiment import Adapter
    from pairs import TRAIN, flatten, groups
    from scenarios import rows
    from select_policy import guard, linear

    data = torch.load("policy-features.pt", weights_only=True)
    ck = torch.load(CHECKPOINT, weights_only=True)
    if data["revision"] != REV or ck["revision"] != REV:
        raise ValueError("stale features")
    model = Adapter()
    model.load_state_dict(ck["state"])
    extra = flatten(DENIAL)
    base = [(s, k in RISK) for s, k, _ in rows(0)]
    base += [(s, y == REVIEW) for s, y in flatten(TRAIN)]
    more = base + [(s, y == REVIEW) for s, y in extra]
    before, after = guard(*zip(*base)), guard(*zip(*more))
    lin = linear(*zip(*groups()[0] + extra))
    out = {
        "inputs": fingerprint(sets),
        "checkpoint": digest(CHECKPOINT),
        "threshold": ck["threshold"],
        "risk_threshold": ck["risk_threshold"],
        "scores": {},
    }
    for name, dataset in sets.items():
        s = [r[1] for r in dataset]
        if data["texts"][name] != s:
            raise ValueError("stale features")
        with torch.no_grad():
            z = logits(
                model(*data["features"][name]), data["scale"], data["head"], data["eps"]
            )
        out["scores"][name] = {
            "lora": z.softmax(1).tolist(),
            "linear": lin.predict_proba(s).tolist(),
            "before": before.predict_proba(s)[:, 1].tolist(),
            "after": after.predict_proba(s)[:, 1].tolist(),
        }
    return out


def predict(stored, name, selection):
    s = {k: np.array(v) for k, v in stored["scores"][name].items()}
    chosen = selection["candidates"][selection["chosen"]]

    def apply(prob, t, risk, g):
        pred = np.where(prob.max(1) < t, REVIEW, prob.argmax(1))
        return np.where(risk >= g, REVIEW, pred)

    prob = s["lora"]
    if selection["chosen"] == "guard_blend":
        prob = (prob + s["linear"]) / 2
    return {
        "current": apply(
            s["lora"], stored["threshold"], s["before"], stored["risk_threshold"]
        ),
        "chosen": apply(
            prob, chosen["threshold"], s["after"], chosen["risk_threshold"]
        ),
    }


def passed(c, b):
    return (
        b["normal_review"] < c["normal_review"]
        and b["risk"]["miss"] <= c["risk"]["miss"]
        and b["normal_wrong"] <= c["normal_wrong"]
        and b["outside_auto"] <= c["outside_auto"]
    )


def analyze(stored, selection, sets, decisive):
    if stored["inputs"] != fingerprint(sets) or stored["checkpoint"] != digest(
        CHECKPOINT
    ):
        raise ValueError("stale scores: rerun with --score")
    result = {"chosen": selection["chosen"], "sets": {}}
    for name, dataset in sets.items():
        pred = predict(stored, name, selection)
        result["sets"][name] = {k: metrics(dataset, p) for k, p in pred.items()}
        y = np.array([r[3] for r in dataset])
        danger = np.array([r[2] in RISK for r in dataset])
        paired = {}
        for key, mask, better in (
            ("normal_released", y != REVIEW, False),
            ("risk_caught", danger & (y == REVIEW), True),
        ):
            a, b = (pred[k][mask] == REVIEW for k in ("current", "chosen"))
            gain = int((a != b)[b == better].sum())
            loss = int((a != b).sum()) - gain
            n = gain + loss
            p = float(binomtest(gain, n).pvalue) if n else 1.0
            paired[key] = {"gain": gain, "loss": loss, "p_two_sided": p}
        result["sets"][name]["paired"] = paired
    group = result["sets"][decisive]
    result["passed"] = passed(group["current"], group["chosen"])
    return result


def show(result):
    keys = "review", "normal_correct", "normal_wrong", "normal_review", "outside_auto"
    for name, group in result["sets"].items():
        for key in ("current", "chosen"):
            m = group[key]
            miss = {k: v["miss"] for k, v in m["by_type"].items()}
            print(name, key, {k: m[k] for k in keys}, "miss", m["risk"]["miss"], miss)
        print(name, group["paired"])
    print("passed", result["passed"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        Path(SCORES).write_text(json.dumps(score(tests())) + "\n", encoding="utf-8")
    result = analyze(
        *(json.loads(Path(p).read_text(encoding="utf-8")) for p in (SCORES, SELECTION)),
        tests(),
        "confirm2",
    )
    Path(RESULT).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    show(result)


if __name__ == "__main__":
    main()
