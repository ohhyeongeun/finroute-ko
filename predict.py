import json
import sys
import time

import numpy as np
import torch

from backbone import REV, Backbone, logits
from corpus import LABELS, data
from experiment import Adapter, route
from review_rules import guarded_label


class Router:
    def __init__(self):
        checkpoint = torch.load("adapter.pt", weights_only=True)
        assert checkpoint["revision"] == REV
        self.model = Adapter()
        self.model.load_state_dict(checkpoint["state"])
        self.model.eval()
        self.t = checkpoint["threshold"]
        self.net = Backbone()

    def guarded(self, text):
        """Opt-in review policy. Preserve the legacy benchmark and default predictions."""
        return guarded_label(text, self(text))

    @torch.no_grad()
    def __call__(self, text):
        if not text.strip() or len(text) > 200 or "<|" in text:
            return "review"
        n = self.net
        z = logits(self.model(*n.features([text])), n.scale, n.head, n.eps)
        return LABELS[int(route(z.softmax(1), self.t)[0])]


if __name__ == "__main__":
    model = Router()
    if sys.argv[1:] == ["--benchmark"]:
        model("송금이 느려요")
        times = []
        outputs = []
        for s, _ in data()[2]:
            start = time.perf_counter()
            outputs.append(model(s))
            times.append((time.perf_counter() - start) * 1000)
        with open("results.json", encoding="utf-8") as f:
            expected = [r["policy"] for r in json.load(f)["examples"]]
        result = {
            "n": len(times),
            "p50_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "agreement": sum(a == b for a, b in zip(outputs, expected)),
        }
        print(result)
        with open("latency.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    elif sys.argv[1:] == ["--guarded"]:
        print(model.guarded(input("가상 문의 > ")))
    else:
        print(model(input("가상 문의 > ")))
