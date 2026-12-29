"""Choose a risk-guard update by grouped cross-validation on training sentences only.

The LoRA weights stay fixed in the product, so its fold copies never train on the
denial pairs. No held-out or confirmation sentence is read here.
"""

import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from backbone import REV, logits
from corpus import split
from denial import DENIAL
from pairs import flatten
from select_policy import FOLDS, REVIEW, SEEDS, adapter, counts, guard, linear, training

CANDIDATES = ("guard", "guard_blend")
# The last policy matched the baseline miss count here and then failed by one.
# Require a real margin this time.
MISS_RATIO = 0.8


def out_of_fold(data):
    texts, family, risk = training()
    extra = flatten(DENIAL)
    for name, rows in (("train", texts), ("denial", extra)):
        if data["revision"] != REV or data["texts"][name] != [s for s, _ in rows]:
            raise ValueError("stale features")
    n = len(texts)
    s = np.array([t for t, _ in texts + extra])
    y = np.array([label for _, label in texts + extra])
    family = np.r_[family, family.max() + 1 + np.arange(len(extra)) // 2]
    old = np.arange(len(y)) < n
    known = np.array([r is not None for r in risk] + [True] * len(extra))
    flag = np.array([bool(r) for r in risk] + [label == REVIEW for _, label in extra])
    x, h = (
        torch.cat([a, b])
        for a, b in zip(
            data["features"]["train"], data["features"]["denial"], strict=True
        )
    )
    head = (data["scale"], data["head"], data["eps"])
    order = np.random.default_rng(0).permutation(family.max() + 1)
    fold = np.empty(len(order), dtype=int)
    fold[order] = np.arange(len(order)) % FOLDS
    fold = fold[family]
    lora = {seed: np.zeros((len(y), 6)) for seed in SEEDS}
    lin = np.zeros((len(y), 6))
    before, after = np.zeros(len(y)), np.zeros(len(y))
    for k in range(FOLDS):
        out, fit = fold == k, fold != k
        lin[out] = linear(s[fit], y[fit]).predict_proba(s[out])
        a, b = fit & known & old, fit & known
        before[out] = guard(s[a], flag[a]).predict_proba(s[out])[:, 1]
        after[out] = guard(s[b], flag[b]).predict_proba(s[out])[:, 1]
        idx = torch.tensor(np.flatnonzero(fit & old))
        for seed in SEEDS:
            m = adapter(x[idx], h[idx], torch.tensor(y[fit & old]), seed, head)
            with torch.no_grad():
                z = logits(m(x[out], h[out]), *head)
            lora[seed][out] = z.softmax(1).numpy()
    keep = known.copy()
    keep[len(split(0)) : 3 * len(split(0))] = False
    return {
        "y": y[keep],
        "flag": flag[keep],
        "old": old[keep],
        "lora": {k: v[keep] for k, v in lora.items()},
        "linear": lin[keep],
        "before": before[keep],
        "after": after[keep],
    }


def total(o, prob, risk, t, g, mask):
    parts = []
    for p in prob.values():
        pred = np.where(p.max(1) < t, REVIEW, p.argmax(1))
        pred = np.where(risk >= g, REVIEW, pred)
        parts.append(counts(pred[mask], o["y"][mask], o["flag"][mask]))
    return {k: sum(c[k] for c in parts) for k in parts[0]}


def choose(o, threshold, risk_threshold):
    every = np.ones(len(o["y"]), dtype=bool)
    base = total(o, o["lora"], o["before"], threshold, risk_threshold, every)
    base_old = total(o, o["lora"], o["before"], threshold, risk_threshold, o["old"])
    prob = {
        "guard": o["lora"],
        "guard_blend": {k: (p + o["linear"]) / 2 for k, p in o["lora"].items()},
    }
    result = {
        "scored": len(o["y"]),
        "normal": int((o["y"] != REVIEW).sum()),
        "risk": int(o["flag"].sum()),
        "seeds": len(SEEDS),
        "miss_ratio": MISS_RATIO,
        "baseline": base,
        "baseline_original": base_old,
        "candidates": {},
        "chosen": None,
    }
    for name in CANDIDATES:
        best = None
        for t in np.arange(0.2, 0.8, 0.02).round(2):
            for g in np.arange(0.3, 0.9, 0.02).round(2):
                r = total(o, prob[name], o["after"], t, g, every)
                if (
                    r["miss"] > MISS_RATIO * base["miss"]
                    or r["normal_wrong"] > base["normal_wrong"]
                    or r["outside_auto"] > base["outside_auto"]
                ):
                    continue
                # Denial pairs must not buy a regression on the original sentences.
                q = total(o, prob[name], o["after"], t, g, o["old"])
                if q["miss"] > base_old["miss"]:
                    continue
                key = (r["normal_review"], r["miss"], r["normal_wrong"], -t, g)
                if best is None or key < best[0]:
                    best = (
                        key,
                        {
                            "threshold": float(t),
                            "risk_threshold": float(g),
                            **r,
                            "original": q,
                        },
                    )
        if best and best[0][0] < base["normal_review"]:
            result["candidates"][name] = best[1]
    if result["candidates"]:
        result["chosen"] = min(
            result["candidates"],
            key=lambda n: (
                result["candidates"][n]["normal_review"],
                result["candidates"][n]["miss"],
                CANDIDATES.index(n),
            ),
        )
    return result


def main():
    torch.set_num_threads(4)
    data = torch.load("policy-features.pt", weights_only=True)
    stored = json.loads(Path("challenge-v3-scores.json").read_text(encoding="utf-8"))
    with threadpool_limits(limits=4):
        o = out_of_fold(data)
    result = choose(o, stored["threshold"], stored["risk_threshold"])
    Path("denial-selection.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
