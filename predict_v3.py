"""Local experiment only. No transactions or network routing."""

import argparse

import torch

from backbone import REV, Backbone, logits
from experiment import Adapter
from features_v3 import quantize
from policy import denial, recall, v03


class GuardedRouter:
    def __init__(self, mode="fp", method="sft90", policy=None):
        """policy: "recall" (default for fp/sft90, the only pair it was tested on), "denial" or "v03"."""
        checkpoint = torch.load(f"{mode}_{method}.pt", weights_only=True)
        assert checkpoint["mode"] == mode and checkpoint["revision"] == REV
        policy = policy or ("recall" if (mode, method) == ("fp", "sft90") else "v03")
        self.policy = {
            "recall": recall,
            "denial": denial,
            "v03": lambda: v03(checkpoint),
        }[policy]()
        self.adapter = Adapter()
        self.adapter.load_state_dict(checkpoint["state"])
        self.net = Backbone()
        if mode == "nf4":
            quantize(self.net)

    @torch.no_grad()
    def route(self, s):
        if not s.strip() or len(s) > 200 or "<|" in s:
            return "review", "invalid"
        if self.policy.risky([s])[0]:
            return "review", "risk"
        n = self.net
        z = logits(self.adapter(*n.features([s])), n.scale, n.head, n.eps)
        return self.policy.classify(s, z.softmax(1)[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fp", "nf4"], default="fp")
    parser.add_argument("--method", choices=["sft60", "sft90", "dpo"], default="sft90")
    parser.add_argument("--policy", choices=["recall", "denial", "v03"])
    args = parser.parse_args()
    router = GuardedRouter(args.mode, args.method, args.policy)
    print(router.route(input("가상 문의 > ")))
