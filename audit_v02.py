"""Reproduce historical predictions separately from the new synthetic challenge."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from challenge import cases
from corpus import LABELS, data
from evaluate_v2 import calibrate, decide
from replay_scores import fingerprint, inputs
from review_rules import guarded_label
from scenarios import RISK, generate, norm, rows

REVIEW = LABELS.index("review")
TARGET = 0.5


def check_sources(records):
    roots = rows(0)
    train, validation, old = data()
    training_texts = [s for s, _ in train] + [s for s, _, _ in roots]
    holdout = (
        [s for s, _ in validation + old]
        + [s for split in (1, 2) for s, _, _ in rows(split)]
        + [s for _, s, _, _ in cases()]
    )
    excluded = set(map(norm, holdout))
    if len(excluded) != len(holdout) or excluded.intersection(
        map(norm, training_texts)
    ):
        raise ValueError("evaluation duplicate or train overlap")
    seen = set()
    counts = Counter()
    for record in records:
        index = record["source"]
        if index not in range(len(roots)):
            raise ValueError("unknown family")
        s, k, y = roots[index]
        key = norm(record["text"])
        if norm(s) not in key or (k, y) != (record["group"], record["label"]):
            raise ValueError("source mismatch")
        if key in excluded or key in seen:
            raise ValueError("overlap or duplicate")
        seen.add(key)
        counts[index] += 1
    if counts != Counter({i: 2500 for i in range(40)}):
        raise ValueError("incomplete expansion")
    return {
        "legacy_train": len(train),
        "roots": len(roots),
        "generated": len(seen),
        "per_root": 2500,
        "normalized_overlaps": 0,
        "root_equivalent": len({norm(s) for s, _, _ in roots} & seen),
    }


def linear_scores(texts, labels, weights=None, vectorizer=None):
    if vectorizer is None:
        vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 3), dtype=np.float32
        )
        vectorizer.fit(texts)
    model = LogisticRegression(C=5, max_iter=300)
    model.fit(vectorizer.transform(texts), labels, sample_weight=weights)

    def predict(s):
        start = time.perf_counter_ns()
        prob = model.predict_proba(vectorizer.transform([s]))[0].tolist()
        return prob, (time.perf_counter_ns() - start) / 1e6

    predict("가상 문의입니다")
    return {k: [predict(s) for s in values] for k, values in inputs().items()}


def interval(mask, miss):
    n = int(mask.sum())
    count = int((mask & miss).sum())
    if not n:
        return {"miss": 0, "n": 0, "rate": None, "ci95": None}
    return {
        "miss": count,
        "n": n,
        "rate": count / n,
        "ci95": list(binomtest(count, n).proportion_ci()),
    }


def metrics(dataset, pred):
    labels = np.array([y for _, _, _, y in dataset])
    groups = np.array([k for _, _, k, _ in dataset])
    risk = np.isin(groups, sorted(RISK))
    normal = labels != REVIEW
    outside = ~risk & ~normal
    auto = pred != REVIEW
    wrong = normal & auto & (pred != labels)
    by_family = {}
    for (family, _, _, y), p in zip(dataset, pred, strict=True):
        by_family.setdefault(family, []).append(y == p)
    pairs = [v for v in by_family.values() if len(v) == 2]
    return {
        "n": len(dataset),
        "review": int((~auto).sum()),
        "review_rate": float((~auto).mean()),
        "risk": interval(risk, auto),
        "by_type": {k: interval(groups == k, auto) for k in sorted(RISK)},
        "normal_n": int(normal.sum()),
        "normal_wrong": int(wrong.sum()),
        "normal_review": int((normal & ~auto).sum()),
        "normal_correct": int((normal & (pred == labels)).sum()),
        "outside_n": int(outside.sum()),
        "outside_auto": int((outside & auto).sum()),
        "pairs": len(pairs),
        "pairs_correct": sum(all(v) for v in pairs),
        "predictions": pred.tolist(),
    }


def policy_scores(prob, threshold, dataset):
    raw = decide(prob, threshold)
    guard = np.array(
        [
            LABELS.index(guarded_label(s, LABELS[p]))
            for (_, s, _, _), p in zip(dataset, raw, strict=True)
        ]
    )
    return {"plain": metrics(dataset, raw), "guarded": metrics(dataset, guard)}


def compare(scores):
    # Fit once per model on validation only. Freeze before either test.
    valid = np.array([p for p, _ in scores["validation"]])
    threshold = calibrate(valid, TARGET)
    result = {
        "threshold": threshold,
        "validation_review": float((decide(valid, threshold) == REVIEW).mean()),
    }
    for split, dataset in [
        ("v02", [(str(i), *row) for i, row in enumerate(rows(2))]),
        ("challenge", list(cases())),
    ]:
        prob, latency = zip(*scores[split])
        result[split] = policy_scores(np.asarray(prob), threshold, dataset)
        result[split]["p95_ms"] = float(np.percentile(latency, 95))
    return result


def regression(replay):
    ref = json.loads(Path("results.json").read_text(encoding="utf-8"))["examples"]
    old = data()[2]
    if [(r["text"], r["target"]) for r in ref] != [(s, LABELS[y]) for s, y in old]:
        raise ValueError("legacy rows changed")
    prob = np.asarray([p for p, _ in replay["scores"]["legacy"]])
    labels = [LABELS[p] for p in decide(prob, replay["threshold"])]
    if labels != [r["policy"] for r in ref]:
        raise ValueError("legacy prediction drift")
    guarded = [guarded_label(s, p) for (s, _), p in zip(old, labels, strict=True)]
    risks = [30, 31, 32]
    return {
        "matches": len(old),
        "base_correct": sum(p == r["target"] for p, r in zip(labels, ref)),
        "guarded_correct": sum(p == r["target"] for p, r in zip(guarded, ref)),
        "miss_before": [i for i in risks if labels[i] != "review"],
        "miss_after": [i for i in risks if guarded[i] != "review"],
        "changed": [i for i, (a, b) in enumerate(zip(labels, guarded)) if a != b],
    }


def main():
    replay = json.loads(Path("replay-v02.json").read_text(encoding="utf-8"))
    if (
        replay["inputs"] != fingerprint()
        or replay["adapter"]
        != hashlib.sha256(Path("adapter.pt").read_bytes()).hexdigest()
    ):
        raise ValueError("regenerate scores with replay_scores.py")
    generated = list(generate())
    result = {
        "source_audit": check_sources(generated),
        "legacy": regression(replay),
        "review_target": TARGET,
    }
    base = data()[0]
    roots = base + [(s, y) for s, _, y in rows(0)]
    expanded = base + [(r["text"], r["label"]) for r in generated]
    # Keep vocabulary and IDF identical to the roots condition in the controlled arm.
    with threadpool_limits(limits=2):
        result["base"] = compare(linear_scores(*zip(*base)))
        result["roots"] = compare(linear_scores(*zip(*roots)))
        result["expanded"] = compare(linear_scores(*zip(*expanded)))
        frozen = TfidfVectorizer(
            analyzer="char", ngram_range=(1, 3), dtype=np.float32
        ).fit([s for s, _ in roots])
        weights = np.array([1.0] * len(base) + [1 / 2500] * len(generated))
        result["balanced"] = compare(
            linear_scores(*zip(*expanded), weights=weights, vectorizer=frozen)
        )
    result["lora"] = compare(replay["scores"])
    Path("audit-results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
