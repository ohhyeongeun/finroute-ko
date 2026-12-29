"""Train with finance labels and a frozen general-logit retention term."""

import json

import torch
import torch.nn.functional as F

from backbone import REV, logits
from experiment import Adapter
from general import ITEMS, prompts
from pairs import groups
from probe import EXTRA


def main():
    torch.set_num_threads(2)
    r, ds, x, h, scale, head, eps = torch.load("fp.pt", weights_only=True)
    g, questions, gx, gh, _, _, _ = torch.load("general.pt", weights_only=True)
    e, new, ex, eh = torch.load("probe.pt", weights_only=True)
    assert r == g == e == REV and questions == prompts() and new == EXTRA
    assert ds == [row for split in groups() for row in split]
    y = torch.tensor([i for _, i in ds])
    n = len(groups()[0])

    def score(m, a, b):
        return logits(m(a, b), scale, head, eps)

    teacher = logits(gh, scale, head, eps)

    def assess(m):
        out = {}
        for key, a, b, target in [
            ("anchor", gx, gh, [i[2] for i in ITEMS]),
            ("fresh", ex, eh, [i[2] for i in EXTRA]),
            ("val", x[n : n + 20], h[n : n + 20], y[n : n + 20]),
            ("finance", x[-80:-30], h[-80:-30], y[-80:-30]),
            ("pairs", x[-30:], h[-30:], y[-30:]),
        ]:
            pred = score(m, a, b).argmax(1)
            out[key] = {
                "hits": int((pred == torch.as_tensor(target)).sum()),
                "n": len(pred),
                "unique": len(pred.unique()),
                "pred": pred.tolist(),
            }
        return out

    model = Adapter()
    report = {"base": assess(model)}
    for seed in (7, 17, 27):
        for weight in (0.0, 0.001, 0.01, 0.1, 1.0):
            torch.manual_seed(seed)
            m = Adapter()
            opt = torch.optim.AdamW(m.parameters(), lr=0.003)
            for step in range(90):
                if step == 60:
                    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
                loss = F.cross_entropy(score(m, x[:n], h[:n]), y[:n])
                if weight:
                    student = score(m, gx, gh)
                    loss += weight * F.mse_loss(student, teacher)
                opt.zero_grad()
                loss.backward()
                opt.step()
            report[f"{seed}-{weight}"] = assess(m)
    for key, row in report.items():
        print(key, {k: (v["hits"], v["unique"]) for k, v in row.items()})
    with open("retention-check.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
