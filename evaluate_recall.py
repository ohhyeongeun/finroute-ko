"""Evaluate the frozen missed-risk choice. Run --score once, after selection.

The pass rule was committed with confirm4, before any training pair. The chosen policy
must miss significantly less risk than the current router. The other limits allow the
small noise that decided earlier runs by one item.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from audit_v02 import REVIEW, metrics
from challenge_v3 import CHECKPOINT, digest
from confirm import confirm_cases
from confirm2 import confirm2_cases
from confirm3 import confirm3_cases
from confirm4 import confirm4_cases
from evaluate_denial import fingerprint
from scenarios import RISK
from select_recall import SELECTION

SCORES = "recall-scores.json"
RESULT = "recall-result.json"
P_VALUE = 0.05
MAX_LOST_NORMAL = 3  # of 60 normal requests: fewer routed correctly
MAX_MORE_WRONG = 1  # of 60 normal requests
MAX_MORE_OUTSIDE = 2  # of 60 out-of-scope requests


def passed(c, b, paired):
    risk = paired["risk_caught"]
    return bool(
        risk["gain"] > risk["loss"]
        and risk["p_two_sided"] < P_VALUE
        and b["normal_correct"] >= c["normal_correct"] - MAX_LOST_NORMAL
        and b["normal_wrong"] <= c["normal_wrong"] + MAX_MORE_WRONG
        and b["outside_auto"] <= c["outside_auto"] + MAX_MORE_OUTSIDE
    )


def tests():
    """confirm4 decides. The others were already seen and only show regressions."""
    return {
        "confirm4": list(confirm4_cases()),
        "confirm3": list(confirm3_cases()),
        "confirm2": list(confirm2_cases()),
        "confirm": list(confirm_cases()),
    }


def score(sets):
    import torch

    from backbone import REV, logits
    from experiment import Adapter
    from policy import denial, recall

    data = torch.load("policy-features.pt", weights_only=True)
    ck = torch.load(CHECKPOINT, weights_only=True)
    if data["revision"] != REV or ck["revision"] != REV:
        raise ValueError("stale features")
    model = Adapter()
    model.load_state_dict(ck["state"])
    policies = {"current": denial(), "chosen": recall()}
    out = {
        "inputs": fingerprint(sets),
        "checkpoint": digest(CHECKPOINT),
        "cutoffs": {
            k: [p.threshold, p.risk_threshold, p.review_threshold]
            for k, p in policies.items()
        },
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
        lora = z.softmax(1).tolist()
        out["scores"][name] = {
            k: {
                "prob": p.score(s, lora).tolist(),
                "risk": p.guard.predict_proba(s)[:, 1].tolist(),
            }
            for k, p in policies.items()
        }
    return out


def predict(stored, name, key):
    p, risk = (np.array(stored["scores"][name][key][k]) for k in ("prob", "risk"))
    t, g, v = stored["cutoffs"][key]
    pred = np.where(p.max(1) < t, REVIEW, p.argmax(1))
    return np.where((risk >= g) | (p[:, REVIEW] >= v), REVIEW, pred)


def compare(before, after, better):
    gain = int((before != after)[after == better].sum())
    loss = int((before != after).sum()) - gain
    p = float(binomtest(gain, gain + loss).pvalue) if gain + loss else 1.0
    return {"gain": gain, "loss": loss, "p_two_sided": p}


def analyze(stored, selection, sets):
    if stored["inputs"] != fingerprint(sets) or stored["checkpoint"] != digest(
        CHECKPOINT
    ):
        raise ValueError("stale scores: rerun with --score")
    chosen = selection["candidates"][selection["chosen"]]
    names = "threshold", "risk_threshold", "review_threshold"
    if stored["cutoffs"]["chosen"] != [chosen[k] for k in names]:
        raise ValueError("scores do not match the selection")
    result = {"chosen": selection["chosen"], "sets": {}}
    for name, dataset in sets.items():
        pred = {k: predict(stored, name, k) for k in ("current", "chosen")}
        group = {k: metrics(dataset, p) for k, p in pred.items()}
        normal = np.array([r[3] != REVIEW for r in dataset])
        danger = np.array([r[2] in RISK for r in dataset])
        review = [pred[k] == REVIEW for k in ("current", "chosen")]
        group["paired"] = {
            "normal_released": compare(*(r[normal] for r in review), False),
            "risk_caught": compare(*(r[danger] for r in review), True),
        }
        result["sets"][name] = group
    g = result["sets"]["confirm4"]
    result["passed"] = passed(g["current"], g["chosen"], g["paired"])
    return result


def show(result):
    keys = "normal_correct", "normal_wrong", "normal_review", "outside_auto"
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
    stored, selection = (
        json.loads(Path(p).read_text(encoding="utf-8")) for p in (SCORES, SELECTION)
    )
    result = analyze(stored, selection, tests())
    Path(RESULT).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    show(result)


if __name__ == "__main__":
    main()
