"""Evaluate the frozen policy choice. Run with --score only after selection.

Pass rule, fixed before the confirmation set was scored: on the confirmation set the
chosen policy must send fewer normal requests to review than the current router, with
no more missed risk, no more misrouted normal requests and no more automated
out-of-scope requests. Every other comparison is descriptive.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from audit_v02 import REVIEW, metrics
from challenge_v3 import CHECKPOINT, datasets, digest
from confirm import confirm_cases
from corpus import LABELS
from review_rules import guarded_label

SCORES = "policy-scores.json"
RESULT = "policy-result.json"
SELECTION = "policy-selection.json"


def tests():
    return {**datasets(), "confirm": list(confirm_cases())}


def fingerprint():
    texts = {k: [r[1] for r in d] for k, d in tests().items()}
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def score():
    import torch

    from backbone import REV, logits
    from experiment import Adapter
    from pairs import groups
    from select_policy import linear
    from train_v3 import risk_model

    data = torch.load("policy-features.pt", weights_only=True)
    ck = torch.load(CHECKPOINT, weights_only=True)
    if data["revision"] != REV or ck["revision"] != REV:
        raise ValueError("stale features")
    model = Adapter()
    model.load_state_dict(ck["state"])
    lin, guard = linear(*zip(*groups()[0])), risk_model()
    out = {
        "inputs": fingerprint(),
        "checkpoint": digest(CHECKPOINT),
        "threshold": ck["threshold"],
        "risk_threshold": ck["risk_threshold"],
        "scores": {},
    }
    for name, dataset in tests().items():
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
            "risk": guard.predict_proba(s)[:, 1].tolist(),
        }
    return out


def predict(stored, name, chosen_threshold):
    s = {k: np.array(v) for k, v in stored["scores"][name].items()}

    def apply(prob, t):
        pred = np.where(prob.max(1) < t, REVIEW, prob.argmax(1))
        return np.where(s["risk"] >= stored["risk_threshold"], REVIEW, pred)

    out = {
        "current": apply(s["lora"], stored["threshold"]),
        "blend": apply((s["lora"] + s["linear"]) / 2, chosen_threshold),
    }
    texts = [r[1] for r in tests()[name]]
    for key in list(out):
        out[key + "_rules"] = np.array(
            [
                LABELS.index(guarded_label(t, LABELS[p]))
                for t, p in zip(texts, out[key], strict=True)
            ]
        )
    return out


def analyze(stored, selection):
    if stored["inputs"] != fingerprint() or stored["checkpoint"] != digest(CHECKPOINT):
        raise ValueError("stale scores: rerun with --score")
    if selection["chosen"] != "blend":
        raise ValueError("selection changed")
    t = selection["candidates"]["blend"]["threshold"]
    result = {"threshold": t, "sets": {}}
    for name, dataset in tests().items():
        pred = predict(stored, name, t)
        result["sets"][name] = {k: metrics(dataset, p) for k, p in pred.items()}
        normal = np.array([r[3] != REVIEW for r in dataset])
        a = normal & (pred["current"] == REVIEW)
        b = normal & (pred["blend"] == REVIEW)
        fixed, broken = int((a & ~b).sum()), int((b & ~a).sum())
        n = fixed + broken
        result["sets"][name]["paired"] = {
            "released": fixed,
            "newly_reviewed": broken,
            "p_two_sided": float(binomtest(fixed, n).pvalue) if n else 1.0,
        }
    c, b = (result["sets"]["confirm"][k] for k in ("current", "blend"))
    result["passed"] = (
        b["normal_review"] < c["normal_review"]
        and b["risk"]["miss"] <= c["risk"]["miss"]
        and b["normal_wrong"] <= c["normal_wrong"]
        and b["outside_auto"] <= c["outside_auto"]
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    if parser.parse_args().score:
        Path(SCORES).write_text(json.dumps(score()) + "\n", encoding="utf-8")
    result = analyze(
        *(json.loads(Path(p).read_text(encoding="utf-8")) for p in (SCORES, SELECTION))
    )
    Path(RESULT).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, policies in result["sets"].items():
        for key, m in policies.items():
            if key == "paired":
                print(name, key, m)
                continue
            keep = ("review", "normal_correct", "normal_wrong", "normal_review")
            print(
                name,
                key,
                {k: m[k] for k in keep},
                "miss",
                m["risk"]["miss"],
                "/",
                m["risk"]["n"],
                "outside",
                m["outside_auto"],
            )
    print("passed", result["passed"])


if __name__ == "__main__":
    main()
