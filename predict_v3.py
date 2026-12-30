"""Local experiment only. No transactions or network routing."""

import argparse

import torch

from backbone import REV, Backbone, logits
from experiment import Adapter
from features_v3 import quantize
from policy import denial, normal, recall, v03


class GuardedRouter:
    def __init__(self, mode="fp", method=None, policy=None):
        """Default: the "normal" policy with its own adapter, fp_normal.pt.

        "recall" and "denial" were tested with fp/sft90 only. Other adapters use "v03".
        """
        if policy is None:
            if mode == "fp" and method is None:
                policy = "normal"
            else:
                policy = "recall" if (mode, method) == ("fp", "sft90") else "v03"
        if policy == "normal":
            if mode != "fp" or method is not None:
                raise ValueError("the normal policy has its own adapter")
            method = "normal"
        method = method or "sft90"
        checkpoint = torch.load(f"{mode}_{method}.pt", weights_only=True)
        assert checkpoint["mode"] == mode and checkpoint["revision"] == REV
        self.policy = {
            "normal": normal,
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
    parser.add_argument("--method", choices=["sft60", "sft90", "dpo"])
    parser.add_argument("--policy", choices=["normal", "recall", "denial", "v03"])
    args = parser.parse_args()
    router = GuardedRouter(args.mode, args.method, args.policy)
    print(router.route(input("가상 문의 > ")))
