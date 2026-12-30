"""Cache frozen Qwen inputs for policy selection and the confirmation run."""

import torch

from backbone import REV, Backbone
from challenge import cases
from confirm import confirm_cases
from confirm2 import confirm2_cases
from confirm3 import confirm3_cases
from confirm4 import confirm4_cases
from confirm5 import confirm5_cases
from confirm6 import confirm6_cases
from denial import DENIAL
from everyday import EVERYDAY
from pairs import flatten, groups
from recall import RECALL


def split_texts():
    train, validation, v02, pairs = ([s for s, _ in g] for g in groups())
    return {
        "train": train,
        "validation": validation,
        "v02": v02,
        "pairs": pairs,
        "challenge": [s for _, s, _, _ in cases()],
        "confirm": [s for _, s, _, _ in confirm_cases()],
        "denial": [s for s, _ in flatten(DENIAL)],
        "recall": [s for s, _ in flatten(RECALL)],
        "everyday": [s for s, _ in EVERYDAY],
        "confirm2": [s for _, s, _, _ in confirm2_cases()],
        "confirm3": [s for _, s, _, _ in confirm3_cases()],
        "confirm4": [s for _, s, _, _ in confirm4_cases()],
        "confirm5": [s for _, s, _, _ in confirm5_cases()],
        "confirm6": [s for _, s, _, _ in confirm6_cases()],
    }


def main():
    net = Backbone()
    out = {
        "revision": REV,
        "texts": split_texts(),
        "scale": net.scale.clone(),
        "head": net.head.clone(),
        "eps": net.eps,
        "features": {},
    }
    for name, texts in out["texts"].items():
        parts = [net.features([s]) for s in texts]
        out["features"][name] = [torch.cat(p) for p in zip(*parts)]
        print(name, len(texts), flush=True)
    torch.save(out, "policy-features.pt")


if __name__ == "__main__":
    main()
