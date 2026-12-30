"""Choose a normal-review fix by grouped cross-validation on training sentences only.

The baseline is the current default (policy.recall) at its own cutoffs. A candidate may
not miss more risk, misroute more normal requests or answer more out-of-scope questions
than the baseline, overall or on the earlier sentences.
"""

import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from backbone import REV, logits
from corpus import split
from denial import DENIAL
from everyday import EVERYDAY
from pairs import flatten
from recall import RECALL
from select_policy import FOLDS, REVIEW, SEEDS, adapter, counts, guard, linear, training

SELECTION = "normal-selection.json"
# "lora" also retrains the adapter on every pair and everyday sentence.
CANDIDATES = ("retrain", "retrain_lora")
LIMITS = "miss", "normal_wrong", "outside_auto"


def out_of_fold(data):
    texts, family, risk = training()
    parts = {
        "train": texts,
        "denial": flatten(DENIAL),
        "recall": flatten(RECALL),
        "everyday": EVERYDAY,
    }
    for name, rows in parts.items():
        if data["revision"] != REV or data["texts"][name] != [s for s, _ in rows]:
            raise ValueError("stale features")
    source = np.repeat(np.arange(4), [len(r) for r in parts.values()])
    rows = [r for part in parts.values() for r in part]
    s = np.array([t for t, _ in rows])
    y = np.array([label for _, label in rows])
    pairs = int(np.isin(source, (1, 2)).sum())
    top = family.max() + 1
    family = np.r_[family, top + np.arange(pairs) // 2]
    family = np.r_[family, top + pairs // 2 + np.arange(len(EVERYDAY))]
    known = np.array([r is not None for r in risk] + [True] * (len(rows) - len(texts)))
    flag = np.array(
        [bool(r) for r in risk]
        + [label == REVIEW for label in y[(source == 1) | (source == 2)]]
        + [False] * len(EVERYDAY)
    )
    x, h = (torch.cat(p) for p in zip(*(data["features"][k] for k in parts)))
    head = (data["scale"], data["head"], data["eps"])
    order = np.random.default_rng(0).permutation(family.max() + 1)
    fold = np.empty(len(order), dtype=int)
    fold[order] = np.arange(len(order)) % FOLDS
    fold = fold[family]
    # The deployed adapter saw only the original training texts.
    use = {"before": source < 3, "after": source < 4}
    fits = {"deployed": source == 0, "retrained": source < 4}
    lora = {k: {seed: np.zeros((len(y), 6)) for seed in SEEDS} for k in fits}
    lin = {k: np.zeros((len(y), 6)) for k in use}
    danger = {k: np.zeros(len(y)) for k in use}
    for k in range(FOLDS):
        out, fit = fold == k, fold != k
        for key, mask in use.items():
            m = fit & mask
            lin[key][out] = linear(s[m], y[m]).predict_proba(s[out])
            m &= known
            danger[key][out] = guard(s[m], flag[m]).predict_proba(s[out])[:, 1]
        for key, mask in fits.items():
            idx = torch.tensor(np.flatnonzero(fit & mask))
            for seed in SEEDS:
                m = adapter(x[idx], h[idx], torch.tensor(y[idx.numpy()]), seed, head)
                with torch.no_grad():
                    p = logits(m(x[out], h[out]), *head).softmax(1).numpy()
                lora[key][seed][out] = p
    keep = known.copy()
    keep[len(split(0)) : 3 * len(split(0))] = False

    def blend(a, b):
        return np.stack([(lora[a][seed] + lin[b])[keep] / 2 for seed in SEEDS])

    return {
        "y": y[keep],
        "flag": flag[keep],
        "old": source[keep] < 3,
        "current": (blend("deployed", "before"), danger["before"][keep]),
        "retrain": (blend("deployed", "after"), danger["after"][keep]),
        "retrain_lora": (blend("retrained", "after"), danger["after"][keep]),
    }


def total(o, name, t, g, v, mask):
    prob, danger = o[name]
    parts = []
    for p in prob:
        pred = np.where(p.max(1) < t, REVIEW, p.argmax(1))
        pred = np.where((danger >= g) | (p[:, REVIEW] >= v), REVIEW, pred)
        parts.append(counts(pred[mask], o["y"][mask], o["flag"][mask]))
    return {k: sum(c[k] for c in parts) for k in parts[0]}


def choose(o, cutoffs):
    every = np.ones(len(o["y"]), dtype=bool)
    base, base_old = (total(o, "current", *cutoffs, m) for m in (every, o["old"]))
    result = {
        "scored": len(o["y"]),
        "normal": int((o["y"] != REVIEW).sum()),
        "risk": int(o["flag"].sum()),
        "seeds": len(SEEDS),
        "baseline": base,
        "baseline_original": base_old,
        "candidates": {},
        "chosen": None,
    }

    def allowed(r, b):
        return (
            all(r[k] <= b[k] for k in LIMITS)
            and r["normal_correct"] >= b["normal_correct"]
        )

    for name in CANDIDATES:
        best = None
        for t in np.arange(0.2, 0.7, 0.04).round(2):
            for g in np.arange(0.3, 0.8, 0.04).round(2):
                for v in np.arange(0.2, 0.7, 0.04).round(2):
                    r = total(o, name, t, g, v, every)
                    if not allowed(r, base):
                        continue
                    q = total(o, name, t, g, v, o["old"])
                    if not allowed(q, base_old):
                        continue
                    key = (-r["normal_correct"], r["miss"], r["normal_wrong"], -t, g, v)
                    if best is None or key < best[0]:
                        cut = dict(
                            zip(
                                ("threshold", "risk_threshold", "review_threshold"),
                                map(float, (t, g, v)),
                            )
                        )
                        best = key, {**cut, **r, "original": q}
        if best:
            result["candidates"][name] = best[1]
    if result["candidates"]:
        # Ties keep the deployed adapter.
        result["chosen"] = max(
            result["candidates"],
            key=lambda n: result["candidates"][n]["normal_correct"],
        )
    return result


def main():
    torch.set_num_threads(4)
    data = torch.load("policy-features.pt", weights_only=True)
    current = json.loads(Path("recall-selection.json").read_text(encoding="utf-8"))
    current = current["candidates"][current["chosen"]]
    names = "threshold", "risk_threshold", "review_threshold"
    with threadpool_limits(limits=4):
        o = out_of_fold(data)
    result = choose(o, [current[k] for k in names])
    Path(SELECTION).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
