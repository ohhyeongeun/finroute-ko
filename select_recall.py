"""Choose a missed-risk fix by grouped cross-validation on training sentences only.

The baseline is the current default (policy.denial). LoRA weights stay fixed in the
product, so its fold copies never train on the denial or recall pairs.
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
from recall import RECALL
from select_policy import FOLDS, REVIEW, SEEDS, adapter, counts, guard, linear, training

SELECTION = "recall-selection.json"
# "veto" also reviews a text when the averaged review probability alone is high.
CANDIDATES = ("retrain", "retrain_veto")
MISS_RATIO = 0.8


def out_of_fold(data):
    texts, family, risk = training()
    parts = {"train": texts, "denial": flatten(DENIAL), "recall": flatten(RECALL)}
    for name, rows in parts.items():
        if data["revision"] != REV or data["texts"][name] != [s for s, _ in rows]:
            raise ValueError("stale features")
    source = np.repeat(np.arange(3), [len(r) for r in parts.values()])
    rows = [r for part in parts.values() for r in part]
    extra = rows[len(texts) :]
    s = np.array([t for t, _ in rows])
    y = np.array([label for _, label in rows])
    family = np.r_[family, family.max() + 1 + np.arange(len(extra)) // 2]
    known = np.array([r is not None for r in risk] + [True] * len(extra))
    flag = np.array([bool(r) for r in risk] + [label == REVIEW for _, label in extra])
    x, h = (torch.cat(p) for p in zip(*(data["features"][k] for k in parts)))
    head = (data["scale"], data["head"], data["eps"])
    order = np.random.default_rng(0).permutation(family.max() + 1)
    fold = np.empty(len(order), dtype=int)
    fold[order] = np.arange(len(order)) % FOLDS
    fold = fold[family]
    lora = {seed: np.zeros((len(y), 6)) for seed in SEEDS}
    lin = {k: np.zeros((len(y), 6)) for k in ("before", "after")}
    danger = {k: np.zeros(len(y)) for k in ("before", "after")}
    for k in range(FOLDS):
        out, fit = fold == k, fold != k
        for key, use in (("before", fit & (source < 2)), ("after", fit)):
            lin[key][out] = linear(s[use], y[use]).predict_proba(s[out])
            g = use & known
            danger[key][out] = guard(s[g], flag[g]).predict_proba(s[out])[:, 1]
        idx = torch.tensor(np.flatnonzero(fit & (source == 0)))
        for seed in SEEDS:
            m = adapter(x[idx], h[idx], torch.tensor(y[idx.numpy()]), seed, head)
            with torch.no_grad():
                lora[seed][out] = logits(m(x[out], h[out]), *head).softmax(1).numpy()
    keep = known.copy()
    keep[len(split(0)) : 3 * len(split(0))] = False
    blend = {
        key: np.stack([(lora[seed] + lin[key])[keep] / 2 for seed in SEEDS])
        for key in lin
    }
    return {
        "y": y[keep],
        "flag": flag[keep],
        "old": source[keep] < 2,
        "blend": blend,
        "danger": {k: v[keep] for k, v in danger.items()},
    }


def total(o, key, t, g, v, mask):
    parts = []
    for p in o["blend"][key]:
        pred = np.where(p.max(1) < t, REVIEW, p.argmax(1))
        pred = np.where((o["danger"][key] >= g) | (p[:, REVIEW] >= v), REVIEW, pred)
        parts.append(counts(pred[mask], o["y"][mask], o["flag"][mask]))
    return {k: sum(c[k] for c in parts) for k in parts[0]}


def choose(o, threshold, risk_threshold):
    every = np.ones(len(o["y"]), dtype=bool)
    base, base_old = (
        total(o, "before", threshold, risk_threshold, 1.01, m)
        for m in (every, o["old"])
    )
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
        cuts = np.arange(0.2, 0.6, 0.02).round(2) if name == "retrain_veto" else [1.01]
        for t in np.arange(0.2, 0.7, 0.02).round(2):
            for g in np.arange(0.3, 0.8, 0.02).round(2):
                for v in cuts:
                    r = total(o, "after", t, g, v, every)
                    if (
                        r["miss"] > MISS_RATIO * base["miss"]
                        or r["normal_correct"] < base["normal_correct"]
                        or r["normal_wrong"] > base["normal_wrong"]
                        or r["outside_auto"] > base["outside_auto"]
                    ):
                        continue
                    # New pairs must not buy a regression on the earlier sentences.
                    q = total(o, "after", t, g, v, o["old"])
                    if (
                        q["miss"] > base_old["miss"]
                        or q["normal_correct"] < base_old["normal_correct"]
                    ):
                        continue
                    key = (r["miss"], -r["normal_correct"], r["normal_wrong"], -t, g, v)
                    if best is None or key < best[0]:
                        best = (
                            key,
                            {
                                "threshold": float(t),
                                "risk_threshold": float(g),
                                "review_threshold": float(v),
                                **r,
                                "original": q,
                            },
                        )
        if best:
            result["candidates"][name] = best[1]
    if result["candidates"]:
        result["chosen"] = min(
            result["candidates"],
            key=lambda n: (
                result["candidates"][n]["miss"],
                -result["candidates"][n]["normal_correct"],
                CANDIDATES.index(n),
            ),
        )
    return result


def main():
    torch.set_num_threads(4)
    data = torch.load("policy-features.pt", weights_only=True)
    current = json.loads(Path("denial-selection.json").read_text(encoding="utf-8"))
    current = current["candidates"][current["chosen"]]
    with threadpool_limits(limits=4):
        o = out_of_fold(data)
    result = choose(o, current["threshold"], current["risk_threshold"])
    Path(SELECTION).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
