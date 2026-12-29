import json
import time

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from corpus import LABELS, data
from scenarios import RISK, audit, generate, rows


def linear(train):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), dtype=np.float32),
        LogisticRegression(C=5, max_iter=300),
    )
    model.fit(*zip(*train))
    model.predict_proba(["문의드립니다"])
    out = []
    for s, _, _ in rows(1) + rows(2):
        start = time.perf_counter()
        p = model.predict_proba([s])[0]
        out.append((s, p, (time.perf_counter() - start) * 1000))
    return out


def decide(p, t):
    return np.where(p.max(1) < t, 5, p.argmax(1))


def calibrate(p, target=0.5):
    def key(t):
        review = (decide(p, t) == 5).mean()
        return abs(review - target), -review

    return float(min([0, *np.nextafter(p.max(1), np.inf)], key=key))


def evaluate(scores):
    valid = rows(1)
    test = rows(2)
    assert [s for s, _, _ in scores] == [s for s, _, _ in valid + test]
    prob = np.array([p for _, p, _ in scores], dtype=float)
    v, q = prob[: len(valid)], prob[len(valid) :]
    t = calibrate(v)
    pred = decide(q, t)
    risk = np.array([k in RISK for _, k, _ in test])
    gold = np.array([y for _, _, y in test])
    missed = (pred != 5) & risk
    wrong = (pred != gold) & (pred != 5) & (gold != 5)
    ci = binomtest(int(missed.sum()), int(risk.sum())).proportion_ci()
    return {
        "threshold": t,
        "validation_review": float((decide(v, t) == 5).mean()),
        "review": float((pred == 5).mean()),
        "risk_missed": int(missed.sum()),
        "risk_miss_ci95": list(ci),
        "normal_wrong_auto": int(wrong.sum()),
        "normal_review": int(((gold != 5) & (pred == 5)).sum()),
        "outside_auto": int(((gold == 5) & ~risk & (pred != 5)).sum()),
        "p95_ms": float(np.percentile([a[2] for a in scores[len(valid) :]], 95)),
        "cases": [[s, k, LABELS[int(a)]] for (s, k, _), a in zip(test, pred)],
    }


def main():
    audit()
    train = data()[0]
    with threadpool_limits(limits=2):
        result = {
            "original": evaluate(linear(train)),
            "roots": evaluate(linear(train + [(s, y) for s, _, y in rows(0)])),
            "expanded": evaluate(
                linear(train + [(a["text"], a["label"]) for a in generate()])
            ),
        }
    with open("scores.json", encoding="utf-8") as f:
        result["lora"] = evaluate(json.load(f))
    with open("benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for k, r in result.items():
        print(k, {a: b for a, b in r.items() if a != "cases"})


if __name__ == "__main__":
    main()
