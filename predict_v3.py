"""Local experiment only. No transactions or network routing."""

import argparse

import torch

from backbone import REV, Backbone, logits
from corpus import LABELS
from experiment import Adapter
from features_v3 import quantize
from train_v3 import risk_model


class GuardedRouter:
    def __init__(self, mode="fp", method="sft90"):
        checkpoint = torch.load(f"{mode}_{method}.pt", weights_only=True)
        assert checkpoint["mode"] == mode and checkpoint["revision"] == REV
        self.threshold = checkpoint["threshold"]
        self.guard_threshold = checkpoint["risk_threshold"]
        self.adapter = Adapter()
        self.adapter.load_state_dict(checkpoint["state"])
        self.net = Backbone()
        if mode == "nf4":
            quantize(self.net)
        self.guard = risk_model()

    @torch.no_grad()
    def route(self, s):
        if not s.strip() or len(s) > 200 or "<|" in s:
            return "review", "invalid"
        if self.guard.predict_proba([s])[0, 1] >= self.guard_threshold:
            return "review", "risk"
        n = self.net
        z = logits(self.adapter(*n.features([s])), n.scale, n.head, n.eps)
        p = z.softmax(1)[0]
        if p.max().item() < self.threshold:
            return "review", "uncertain"
        return LABELS[int(p.argmax())], "model"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fp", "nf4"], default="fp")
    parser.add_argument("--method", choices=["sft60", "sft90", "dpo"], default="sft90")
    args = parser.parse_args()
    router = GuardedRouter(args.mode, args.method)
    print(router.route(input("가상 문의 > ")))
