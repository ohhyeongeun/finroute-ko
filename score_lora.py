import json
import time

import torch

from backbone import logits
from corpus import data
from predict import Router
from scenarios import rows


@torch.no_grad()
def main():
    m = Router()
    n = m.net

    def score(s):
        z = logits(m.model(*n.features([s])), n.scale, n.head, n.eps)
        return z.softmax(1)[0].tolist()

    score("문의드립니다")
    out = []
    for s, _, _ in rows(1) + rows(2):
        start = time.perf_counter()
        prob = score(s)
        out.append([s, prob, (time.perf_counter() - start) * 1000])
    with open("results.json", encoding="utf-8") as f:
        ref = json.load(f)["examples"]
    old = [m(s) for s, _ in data()[2]]
    assert old == [a["policy"] for a in ref]
    with open("scores.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
