"""Descriptive sensitivity on the test set. Never used for model selection."""

import argparse
import json
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from corpus import LABELS, data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local",
        type=float,
        default=0.0,
        help="cost per local call, in external call units",
    )
    parser.add_argument(
        "--error",
        type=float,
        default=0.0,
        help="penalty per wrong automatic route, same units",
    )
    args = parser.parse_args()
    assert min(args.local, args.error) >= 0
    train, _, test = data()
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3)), LogisticRegression(C=5)
    )
    model.fit(*zip(*train))
    model.predict(["송금이 느려요"])
    times = []
    predictions = []
    for s, _ in test:
        start = time.perf_counter()
        predictions.append(LABELS[model.predict([s])[0]])
        times.append((time.perf_counter() - start) * 1000)
    print("TF-IDF ms p50/p95", np.percentile(times, [50, 95]))
    with open("results.json", encoding="utf-8") as f:
        rows = json.load(f)["examples"]
    assert [s for s, _ in test] == [r["text"] for r in rows]
    print("model auto wrong_auto missed_review normalized_cost")
    for t in [None, 0, 0.7, 0.9, 0.95, 1.01]:
        labels = (
            predictions
            if t is None
            else [r["raw"] if r["score"] >= t else "review" for r in rows]
        )
        auto = sum(a != "review" for a in labels)
        wrong = sum(a != "review" and a != r["target"] for a, r in zip(labels, rows))
        missed = sum(
            a != "review" and r["target"] == "review" for a, r in zip(labels, rows)
        )
        cost = args.local * len(rows) + len(rows) - auto + args.error * wrong
        print(
            "tfidf" if t is None else f"replay@{t}", auto, wrong, missed, round(cost, 3)
        )


if __name__ == "__main__":
    main()
