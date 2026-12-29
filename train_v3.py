import copy
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from backbone import REV, logits
from evaluate_v2 import calibrate, decide
from experiment import Adapter
from pairs import TRAIN, flatten, groups
from scenarios import RISK, rows


def risk_model():
    train = [(s, k in RISK) for s, k, _ in rows(0)] + [
        (s, y == 5) for s, y in flatten(TRAIN)
    ]
    clf = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4)),
        LogisticRegression(C=5, class_weight="balanced"),
    )
    return clf.fit(*zip(*train))


def preference(z, ref, chosen, rejected, beta=0.2):
    delta = z - ref
    i = torch.arange(len(z))
    return -F.logsigmoid(beta * (delta[i, chosen] - delta[i, rejected])).mean()


def evaluate(prob, risk):
    _, val, test, pairs = groups()
    cut = len(val)
    t = calibrate(prob[:cut])
    base = decide(prob, t)
    # Choose the lowest risk cutoff allowing at most one extra normal review on validation.
    normal = np.array([y != 5 for _, y in val])
    threshold = min(
        a
        for a in [0.0, *np.nextafter(risk[:cut], np.inf)]
        if ((base[:cut] != 5) & normal & (risk[:cut] >= a)).sum() <= 1
    )
    out = {"threshold": float(t), "risk_threshold": float(threshold)}
    for name, p in [("plain", base), ("guard", np.where(risk >= threshold, 5, base))]:
        a = p[cut : cut + len(test)]
        b = p[cut + len(test) :]
        y = np.array([label for _, label in test])
        g = np.array([label for _, label in pairs])
        danger = np.array([k in RISK for _, k, _ in rows(2)])
        out[name] = {
            "review": int((a == 5).sum()),
            "miss": int(((a != 5) & danger).sum()),
            "correct_normal": int(((a == y) & (y != 5)).sum()),
            "wrong_normal": int(((a != y) & (a != 5) & (y != 5)).sum()),
            "pair_miss": int((b[1::2] != 5).sum()),
            "pair_correct": int((b == g).reshape(-1, 2).all(1).sum()),
            "pair_normal_review": int((b[::2] == 5).sum()),
            "predictions": p[cut:].tolist(),
        }
    return out


def run(mode, seed, risk):
    train, *_rest = groups()
    rev, ds, x, h, scale, head, eps = torch.load(mode + ".pt", weights_only=True)
    assert rev == REV and ds == [r for split in groups() for r in split]
    torch.manual_seed(seed)
    y = torch.tensor([label for _, label in train])
    n = len(y)

    def scores(m):
        return logits(m(x[:n], h[:n]), scale, head, eps)

    def fit(m, steps, ref=None):
        optimizer = torch.optim.AdamW(
            m.parameters(), lr=0.003 if ref is None else 0.0005
        )
        if ref is not None:
            rejected = ref.scatter(1, y[:, None], -torch.inf).argmax(1)
        for _ in range(steps):
            z = scores(m)
            loss = (
                F.cross_entropy(z, y)
                if ref is None
                else preference(z, ref, y, rejected)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return m

    sft = fit(Adapter(), 60)
    ref = scores(sft).detach()
    variants = {
        "sft60": sft,
        "sft90": fit(copy.deepcopy(sft), 30),
        "dpo": fit(copy.deepcopy(sft), 30, ref),
    }
    report = {}
    for name, m in variants.items():
        p = (
            logits(m(x[n:], h[n:]), scale, head, eps)
            .detach()
            .softmax(1)
            .double()
            .numpy()
        )
        report[name] = evaluate(p, risk)
        if seed == 7:
            torch.save(
                {
                    "state": m.state_dict(),
                    "revision": REV,
                    "mode": mode,
                    "threshold": report[name]["threshold"],
                    "risk_threshold": report[name]["risk_threshold"],
                },
                f"{mode}_{name}.pt",
            )
    return report


def main():
    torch.set_num_threads(2)
    risk = risk_model().predict_proba([s for split in groups()[1:] for s, _ in split])[
        :, 1
    ]
    result = {}
    for mode in ["fp", "nf4"]:
        for seed in [7, 17, 27]:
            result[f"{mode}_{seed}"] = run(mode, seed, risk)
    with open("v3.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    for mode in ["fp", "nf4"]:
        for method in ["sft60", "sft90", "dpo"]:
            for policy in ["plain", "guard"]:
                runs = [result[f"{mode}_{s}"][method][policy] for s in [7, 17, 27]]
                print(
                    mode,
                    method,
                    policy,
                    {
                        k: round(float(np.mean([r[k] for r in runs])), 2)
                        for k in runs[0]
                        if k != "predictions"
                    },
                )


if __name__ == "__main__":
    main()
