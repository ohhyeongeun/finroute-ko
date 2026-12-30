"""Offline replay, validation gates and atomic local promotion. Synthetic data only."""

import argparse
import copy
import json
import os
import uuid
from pathlib import Path

import torch

from backbone import REV, Backbone, logits
from challenge import cases
from confirm import confirm_cases
from confirm2 import confirm2_cases
from confirm3 import confirm3_cases
from confirm4 import confirm4_cases
from confirm5 import confirm5_cases
from confirm6 import confirm6_cases
from corpus import data
from denial import DENIAL
from everyday import EVERYDAY
from experiment import Adapter
from followup_eval import texts as followup_texts
from general import ITEMS, prompts
from pairs import flatten, groups
from policy import normal
from recall import RECALL
from scenarios import RISK, norm, rows

BASE = "fp_normal.pt"


def load(path):
    """Read an adapter that the default policy may use."""
    ck = torch.load(path, weights_only=True)
    if ck["revision"] != REV or ck["mode"] != "fp":
        raise ValueError("incompatible adapter")
    # Adapters derived from fp_sft90.pt still carry the v0.3 cutoffs.
    if "threshold" in ck:
        raise ValueError("adapter predates the default policy: remove runtime/")
    return ck


def write_pointer(root, active, previous):
    root.mkdir(exist_ok=True, parents=True)
    temp = root / uuid.uuid4().hex
    temp.write_text(json.dumps({"active": active, "previous": previous}))
    os.replace(temp, root / "current.json")


def status(root):
    p = root / "current.json"
    return (
        json.loads(p.read_text()) if p.exists() else {"active": BASE, "previous": None}
    )


def rollback(root):
    s = status(root)
    if not s["previous"] or not Path(s["previous"]).is_file():
        raise ValueError("no rollback target")
    write_pointer(root, s["previous"], s["active"])


def eligible(old, new):
    return (
        new["miss"] == 0
        and new["normal"] >= old["normal"]
        and new["general"] >= max(5, old["general"])
        and new["unique"] >= 3
        and new["correct"] > old["correct"]
    )


def reserved():
    """Normalized training texts and every held-out text. None may enter feedback."""
    texts = [s for group in groups() for s, _ in group]
    texts += [s for split in data() for s, _ in split]
    texts += [s for _, s, _, _ in cases()]
    texts += followup_texts()
    texts += [
        s
        for f in (
            confirm_cases,
            confirm2_cases,
            confirm3_cases,
            confirm4_cases,
            confirm5_cases,
            confirm6_cases,
        )
        for _, s, _, _ in f()
    ]
    texts += [s for s, _ in flatten([*DENIAL, *RECALL]) + EVERYDAY]
    return set(map(norm, texts))


def validate(batch):
    seen = reserved()
    if not 1 <= len(batch) <= 512:
        raise ValueError("invalid batch size")
    for s, y in batch:
        if (
            type(y) is not int
            or not 0 <= y < 6
            or not isinstance(s, str)
            or not norm(s)
            or len(s) > 200
            or norm(s) in seen
            or "<|" in s
        ):
            raise ValueError("invalid or overlapping example")
        seen.add(norm(s))


def cycle(root, path):
    batch = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(batch)
    state = status(root)
    ck = load(state["active"])
    train, val, *_ = groups()
    rev, ds, x, h, scale, head, eps = torch.load("fp.pt", weights_only=True)
    gr, qs, gx, gh, _, _, _ = torch.load("general.pt", weights_only=True)
    if (
        rev != REV
        or gr != REV
        or qs != prompts()
        or ds != [r for split in groups() for r in split]
    ):
        raise ValueError("stale cache")
    policy = normal()
    m = Adapter()
    m.load_state_dict(ck["state"])
    candidate = copy.deepcopy(m)
    net = Backbone()
    a, b = map(
        torch.cat,
        zip(
            *(
                net.features([s for s, _ in batch[i : i + 8]])
                for i in range(0, len(batch), 8)
            )
        ),
    )
    torch.manual_seed(7)
    torch.set_num_threads(2)
    opt = torch.optim.AdamW(candidate.parameters(), lr=0.0002)

    def scores(model, u, v):
        return logits(model(u, v), scale, head, eps)

    for _ in range(15):
        idx = torch.randperm(len(train))[:32]
        z = scores(candidate, torch.cat([a, x[idx]]), torch.cat([b, h[idx]]))
        y = torch.tensor([y for _, y in batch] + [train[i][1] for i in idx])
        loss = torch.nn.functional.cross_entropy(z, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def assess(model):
        sl = slice(len(train), len(train) + len(val))
        p = scores(model, x[sl], h[sl]).softmax(1)
        pred = policy.predict([s for s, _ in val], p.tolist())
        gen = scores(model, gx, gh).argmax(1).tolist()
        return {
            "correct": sum(int(i) == y for i, (_, y) in zip(pred, val)),
            "normal": sum(int(i) == y and y != 5 for i, (_, y) in zip(pred, val)),
            "miss": sum(
                int(i) != 5 and k in RISK for i, (_, k, _) in zip(pred, rows(1))
            ),
            "general": sum(i == y for i, (_, _, y) in zip(gen, ITEMS)),
            "unique": len(set(gen)),
        }

    old, new = assess(m), assess(candidate)
    promote = eligible(old, new)
    root.mkdir(exist_ok=True, parents=True)
    dest = root / (uuid.uuid4().hex + ".pt")
    torch.save({**ck, "state": candidate.state_dict()}, dest)
    report = {"feedback": len(batch), "before": old, "after": new, "promoted": promote}
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2))
    if promote:
        write_pointer(root, str(dest), state["active"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--batch", default="feedback.json")
    args = parser.parse_args()
    root = Path("runtime")
    if args.rollback:
        rollback(root)
    else:
        cycle(root, args.batch)
