"""Train the adapter picked by select_normal.py: the SFT90 recipe on every training text."""

import torch

from backbone import REV
from denial import DENIAL
from everyday import EVERYDAY
from pairs import flatten, groups
from recall import RECALL
from select_policy import adapter

CHECKPOINT = "fp_normal.pt"
SEED = 7


def main():
    torch.set_num_threads(4)
    data = torch.load("policy-features.pt", weights_only=True)
    parts = {
        "train": groups()[0],
        "denial": flatten(DENIAL),
        "recall": flatten(RECALL),
        "everyday": EVERYDAY,
    }
    for name, rows in parts.items():
        if data["revision"] != REV or data["texts"][name] != [s for s, _ in rows]:
            raise ValueError("stale features")
    x, h = (torch.cat(p) for p in zip(*(data["features"][k] for k in parts)))
    y = torch.tensor([label for rows in parts.values() for _, label in rows])
    model = adapter(x, h, y, SEED, (data["scale"], data["head"], data["eps"]))
    state = {"state": model.state_dict(), "revision": REV, "mode": "fp"}
    torch.save(state, CHECKPOINT)
    print("trained on", len(y))


if __name__ == "__main__":
    main()
