"""Send fewer normal requests to review. Judged once on confirm6; run --score once.

The limits were committed with confirm6, before any new training sentence. The chosen
policy must route significantly more normal requests correctly than policy.recall().
Answering more requests can also cause more mistakes, so each kind has a limit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_v02 import REVIEW, metrics
from challenge_v3 import CHECKPOINT, digest
from confirm4 import confirm4_cases
from confirm5 import confirm5_cases
from confirm6 import confirm6_cases
from evaluate_denial import fingerprint
from evaluate_recall import compare, predict
from scenarios import RISK
from select_normal import SELECTION
from train_normal import CHECKPOINT as NEW_CHECKPOINT

SCORES = "normal-scores.json"
RESULT = "normal-result.json"
P_VALUE = 0.05
MAX_MORE_MISS = 2  # of 240 risk requests
MAX_MORE_WRONG = 4  # of 200 normal requests
MAX_MORE_OUTSIDE = 4  # of 100 out-of-scope requests


def checks(c, b, normal):
    """c and b are audit_v02.metrics of the current and chosen policy."""
    return {
        "normal_correct": bool(
            normal["gain"] > normal["loss"] and normal["p_two_sided"] < P_VALUE
        ),
        "risk_miss": b["risk"]["miss"] <= c["risk"]["miss"] + MAX_MORE_MISS,
        "normal_wrong": b["normal_wrong"] <= c["normal_wrong"] + MAX_MORE_WRONG,
        "outside_auto": b["outside_auto"] <= c["outside_auto"] + MAX_MORE_OUTSIDE,
    }


def tests():
    """confirm6 decides. The others were already seen and only show regressions."""
    return {
        "confirm6": list(confirm6_cases()),
        "confirm5": list(confirm5_cases()),
        "confirm4": list(confirm4_cases()),
    }


def score(sets):
    import torch

    from backbone import REV, logits
    from experiment import Adapter
    from policy import normal, recall

    data = torch.load("policy-features.pt", weights_only=True)
    out = {"inputs": fingerprint(sets), "checkpoints": {}, "cutoffs": {}, "scores": {}}
    for key, path, policy in (
        ("current", CHECKPOINT, recall()),
        ("chosen", NEW_CHECKPOINT, normal()),
    ):
        ck = torch.load(path, weights_only=True)
        if data["revision"] != REV or ck["revision"] != REV:
            raise ValueError("stale features")
        model = Adapter()
        model.load_state_dict(ck["state"])
        out["checkpoints"][key] = digest(path)
        out["cutoffs"][key] = [
            policy.threshold,
            policy.risk_threshold,
            policy.review_threshold,
        ]
        for name, dataset in sets.items():
            s = [r[1] for r in dataset]
            if data["texts"][name] != s:
                raise ValueError("stale features")
            with torch.no_grad():
                z = logits(
                    model(*data["features"][name]),
                    data["scale"],
                    data["head"],
                    data["eps"],
                )
            lora = z.softmax(1).tolist()
            out["scores"].setdefault(name, {})[key] = {
                "lora": lora,
                "prob": policy.score(s, lora).tolist(),
                "risk": policy.guard.predict_proba(s)[:, 1].tolist(),
            }
    return out


def analyze(stored, selection, sets):
    files = {"current": digest(CHECKPOINT), "chosen": digest(NEW_CHECKPOINT)}
    if stored["inputs"] != fingerprint(sets) or stored["checkpoints"] != files:
        raise ValueError("stale scores: rerun with --score")
    chosen = selection["candidates"][selection["chosen"]]
    names = "threshold", "risk_threshold", "review_threshold"
    if stored["cutoffs"]["chosen"] != [chosen[k] for k in names]:
        raise ValueError("scores do not match the selection")
    result = {"chosen": selection["chosen"], "sets": {}}
    for name, dataset in sets.items():
        pred = {k: predict(stored, name, k) for k in ("current", "chosen")}
        group = {k: metrics(dataset, p) for k, p in pred.items()}
        y = np.array([r[3] for r in dataset])
        danger = np.array([r[2] in RISK for r in dataset])
        right = [(pred[k] == y)[y != REVIEW] for k in ("current", "chosen")]
        caught = [(pred[k] == REVIEW)[danger] for k in ("current", "chosen")]
        group["paired"] = {
            "normal_correct": compare(*right, True),
            "risk_caught": compare(*caught, True),
        }
        result["sets"][name] = group
    g = result["sets"]["confirm6"]
    result["checks"] = checks(g["current"], g["chosen"], g["paired"]["normal_correct"])
    result["passed"] = all(result["checks"].values())
    return result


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
    keys = "normal_correct", "normal_wrong", "normal_review", "outside_auto"
    for name, group in result["sets"].items():
        for key in ("current", "chosen"):
            m = group[key]
            miss = {k: v["miss"] for k, v in m["by_type"].items()}
            print(name, key, {k: m[k] for k in keys}, "miss", m["risk"]["miss"], miss)
        print(name, group["paired"])
    print(result["checks"], "passed", result["passed"])


if __name__ == "__main__":
    main()
