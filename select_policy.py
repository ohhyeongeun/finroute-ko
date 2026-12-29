"""Choose a normal-review fix by grouped cross-validation on training sentences only.

No validation, test, challenge or confirmation sentence is read here.
"""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from backbone import REV, logits
from corpus import split
from experiment import Adapter
from pairs import TRAIN, groups
from scenarios import RISK, rows

REVIEW = 5
FOLDS = 5
SEEDS = (7, 17, 27)
CANDIDATES = ("current", "prior", "blend", "prior_blend")


def training():
    """Rows with a family id. Prefix variants and contrast twins stay together."""
    texts = groups()[0]
    roots = split(0)
    n = len(roots)
    family = [i % n for i in range(3 * n)]
    family += [n + i for i in range(len(rows(0)))]
    start = n + len(rows(0))
    family += [start + i // 2 for i in range(2 * len(TRAIN))]
    # Guard labels follow train_v3.risk_model: only v0.2 roots and contrast pairs.
    risk = [None] * (3 * n) + [k in RISK for _, k, _ in rows(0)]
    risk += [y == REVIEW for _, y in texts[-2 * len(TRAIN) :]]
    if not len(texts) == len(family) == len(risk):
        raise ValueError("training layout changed")
    return texts, np.array(family), risk


def linear(texts, labels):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), dtype=np.float32),
        LogisticRegression(C=5, max_iter=300, class_weight="balanced"),
    )
    return model.fit(texts, labels)


def guard(texts, labels):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4)),
        LogisticRegression(C=5, class_weight="balanced"),
    )
    return model.fit(texts, labels)


def adapter(x, h, y, seed, head):
    """SFT60 followed by SFT30 with a fresh optimizer, as in train_v3.run."""
    torch.manual_seed(seed)
    model = Adapter()
    for steps in (60, 30):
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(steps):
            loss = torch.nn.functional.cross_entropy(logits(model(x, h), *head), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def prior_shift(labels):
    """Log odds of review against the mean other class. Computed, not tuned."""
    n = np.bincount(labels, minlength=6)
    return float(np.log(n[REVIEW] / n[:REVIEW].mean()))


def combine(name, z, lin, shift):
    z = np.array(z, dtype=float)
    if name.startswith("prior"):
        z[:, REVIEW] -= shift
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return (p + lin) / 2 if name.endswith("blend") else p


def decide(prob, risk, t, g):
    pred = np.where(prob.max(1) < t, REVIEW, prob.argmax(1))
    return np.where(risk >= g, REVIEW, pred)


def counts(pred, y, danger):
    normal = y != REVIEW
    return {
        "normal_correct": int((normal & (pred == y)).sum()),
        "normal_wrong": int((normal & (pred != y) & (pred != REVIEW)).sum()),
        "normal_review": int((normal & (pred == REVIEW)).sum()),
        "miss": int((danger & (pred != REVIEW)).sum()),
        "outside_auto": int((~normal & ~danger & (pred != REVIEW)).sum()),
    }


def out_of_fold(data):
    texts, family, risk = training()
    if data["revision"] != REV or data["texts"]["train"] != [s for s, _ in texts]:
        raise ValueError("stale features")
    s = np.array([t for t, _ in texts])
    y = np.array([label for _, label in texts])
    x, h = data["features"]["train"]
    head = (data["scale"], data["head"], data["eps"])
    order = np.random.default_rng(0).permutation(family.max() + 1)
    fold = np.empty(len(order), dtype=int)
    fold[order] = np.arange(len(order)) % FOLDS
    fold = fold[family]
    known = np.array([r is not None for r in risk])
    flag = np.array([bool(r) for r in risk])
    z = {seed: np.zeros((len(y), 6)) for seed in SEEDS}
    lin, danger = np.zeros((len(y), 6)), np.zeros(len(y))
    shift = np.zeros(len(y))
    for k in range(FOLDS):
        out, fit = fold == k, fold != k
        lin[out] = linear(s[fit], y[fit]).predict_proba(s[out])
        danger[out] = guard(s[fit & known], flag[fit & known]).predict_proba(s[out])[
            :, 1
        ]
        shift[out] = prior_shift(y[fit])
        idx = torch.tensor(np.flatnonzero(fit))
        for seed in SEEDS:
            m = adapter(x[idx], h[idx], torch.tensor(y[fit]), seed, head)
            with torch.no_grad():
                z[seed][out] = logits(m(x[out], h[out]), *head).numpy()
    # One row per hand-written sentence: drop the prefixed copies from scoring.
    keep = np.ones(len(y), dtype=bool)
    keep[len(split(0)) : 3 * len(split(0))] = False
    return y, keep, known, flag, z, lin, danger, shift


def choose(data, risk_threshold):
    y, keep, known, flag, z, lin, danger, shift = out_of_fold(data)
    keep &= known  # Only sentences with an explicit risk label can count as a miss.
    current = json.loads(Path("challenge-v3-scores.json").read_text(encoding="utf-8"))
    report = {}
    for name in CANDIDATES:
        prob = {}
        for seed in SEEDS:
            p = np.vstack(
                [
                    combine(name, z[seed][i : i + 1], lin[i : i + 1], shift[i])
                    for i in range(len(y))
                ]
            )
            prob[seed] = p[keep]
        args = danger[keep], y[keep], flag[keep]

        def total(t, prob=prob, args=args):
            r = [
                counts(decide(prob[s], args[0], t, risk_threshold), args[1], args[2])
                for s in SEEDS
            ]
            return {k: sum(a[k] for a in r) for k in r[0]}

        grid = {0.0: total(0.0)}
        grid.update({round(t, 2): total(t) for t in np.arange(0.2, 0.96, 0.02)})
        report[name] = grid
    limit = report["current"]
    base = limit[min(limit, key=lambda t: abs(t - current["threshold"]))]
    result = {
        "scored": int(keep.sum()),
        "seeds": len(SEEDS),
        "normal": int((y[keep] != REVIEW).sum()),
        "risk": int(flag[keep].sum()),
        "baseline": base,
        "candidates": {},
    }
    for name, grid in report.items():
        # Never miss more risk or misroute more normal requests than the current router.
        ok = {
            t: r
            for t, r in grid.items()
            if r["miss"] <= base["miss"]
            and r["normal_wrong"] <= base["normal_wrong"]
            and r["outside_auto"] <= base["outside_auto"]
        }
        if ok:
            t = min(ok, key=lambda t: (ok[t]["normal_review"], ok[t]["miss"], -t))
            result["candidates"][name] = {"threshold": float(t), **ok[t]}
    result["chosen"] = min(
        result["candidates"],
        key=lambda n: (
            result["candidates"][n]["normal_review"],
            result["candidates"][n]["miss"],
            CANDIDATES.index(n),
        ),
    )
    return result, report


def main():
    torch.set_num_threads(2)
    data = torch.load("policy-features.pt", weights_only=True)
    stored = json.loads(Path("challenge-v3-scores.json").read_text(encoding="utf-8"))
    with threadpool_limits(limits=2):
        result, _ = choose(data, stored["risk_threshold"])
    Path("policy-selection.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
