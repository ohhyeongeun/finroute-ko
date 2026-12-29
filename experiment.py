import copy
import json
import time

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from torch import nn

from backbone import REV, logits
from corpus import LABELS, data


class Adapter(nn.Module):
    """Delta W = B A at last MLP down_proj. alpha = rank."""

    def __init__(self, rank=8):
        super().__init__()
        self.a = nn.Linear(4864, rank, bias=False)
        self.b = nn.Linear(rank, 896, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x, h):
        return h + self.b(self.a(x))


def metrics(y, p):
    return {
        "accuracy": float((y == p).float().mean()),
        "macro_f1": float(
            f1_score(y, p, labels=list(range(6)), average="macro", zero_division=0)
        ),
        "old_correct": int((y[y < 4] == p[y < 4]).sum()),
        "new_correct": int((y[y >= 4] == p[y >= 4]).sum()),
        "matrix": confusion_matrix(y, p, labels=list(range(6))).tolist(),
    }


def route(prob, t):
    confidence, p = prob.max(1)
    return torch.where(confidence < t, 5, p)


def choose(prob, y):
    # Validation only. Prefer no missed review cases, then more correct automatic routes.
    def key(t):
        p = route(prob, t)
        return (-int(((y == 5) & (p != 5)).sum()), int((p == y).sum()), -t)

    return max([0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01], key=key)


def main():
    train, val, test = data()
    d = torch.load("cache.pt", weights_only=True)
    assert d["rows"] == train + val + test and d["revision"] == REV
    x, h = d["x"], d["h"]
    y = torch.tensor([i for _, i in d["rows"]])
    end = len(train)
    v = slice(end, end + len(val))
    q = slice(v.stop, None)

    def scores(model, index):
        return logits(model(x[index], h[index]), d["scale"], d["head"], d["eps"])

    def fit(model, indices, steps=60):
        opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(steps):
            loss = nn.functional.cross_entropy(scores(model, indices), y[indices])
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model

    def measure(m):
        return metrics(y[q], scores(m, q).detach().argmax(1))

    baseline = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3)), LogisticRegression(C=5)
    )
    baseline.fit(*zip(*train))
    pred = torch.tensor(baseline.predict([s for s, _ in test]))
    report = {
        "revision": REV,
        "feature_seconds": d["seconds"],
        "tfidf": metrics(y[q], pred),
        "base": measure(Adapter()),
        "runs": {},
    }
    old = torch.where(y[:end] < 4)[0]
    new = torch.where(y[:end] >= 4)[0]
    for seed in [7, 17, 27]:
        torch.manual_seed(seed)
        start = time.perf_counter()
        m = fit(Adapter(), old)
        naive = fit(copy.deepcopy(m), new)
        # One randomly selected template variant per old intent and source.
        replay = old.view(3, -1)[torch.randint(3, (32,)), torch.arange(32)]
        mixed = fit(copy.deepcopy(m), torch.cat([new, replay]))
        joint = fit(Adapter(), torch.arange(end))
        r = {
            "stage1": measure(m),
            "naive": measure(naive),
            "replay": measure(mixed),
            "joint": measure(joint),
            "seconds": time.perf_counter() - start,
        }
        t = choose(scores(mixed, v).detach().softmax(1), y[v])
        prob = scores(mixed, q).detach().softmax(1)
        p = route(prob, t)
        r["policy"] = dict(
            threshold=t,
            auto=int((p != 5).sum()),
            wrong_auto=int(((p != 5) & (p != y[q])).sum()),
            missed_review=int(((p != 5) & (y[q] == 5)).sum()),
            **metrics(y[q], p),
        )
        report["runs"][seed] = r
        if seed == 7:
            torch.save(
                {"state": mixed.state_dict(), "threshold": t, "revision": REV},
                "adapter.pt",
            )
            report["examples"] = [
                {
                    "text": s,
                    "target": LABELS[i],
                    "raw": LABELS[int(a)],
                    "policy": LABELS[int(b)],
                    "score": round(float(c), 5),
                }
                for (s, i), a, b, c in zip(test, prob.argmax(1), p, prob.max(1).values)
            ]
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
