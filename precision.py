"""Compare weight round-trips with a fixed FP32 adapter on paired examples."""

import gc
import json
import time

import torch

from backbone import logits
from features_v3 import pack, unpack
from pairs import groups
from predict_v3 import GuardedRouter


def int8(w):
    x = w.view(-1, 64)
    s = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    return (x / s).round().to(torch.int8), s


@torch.no_grad()
def measure(mode):
    m = GuardedRouter(policy="v03")
    n = m.net
    size = 0
    for layer in n.lm.model.layers.modules():
        if not isinstance(layer, torch.nn.Linear):
            continue
        w = layer.weight
        if mode == "fp":
            size += w.numel() * 4
            continue
        codes, s = (pack if mode == "nf4" else int8)(w)
        size += codes.numel() + 4 * s.numel()
        w.copy_((unpack(codes, s) if mode == "nf4" else codes * s).view_as(w))
    test = groups()[-1]
    n.features(["테스트"])
    start = time.perf_counter()
    p = []
    for i in range(0, len(test), 10):
        x, h = n.features([s for s, _ in test[i : i + 10]])
        p.extend(logits(m.adapter(x, h), n.scale, n.head, n.eps).argmax(1).tolist())
    return {
        "linear_bytes": size,
        "seconds": time.perf_counter() - start,
        "raw_correct": sum(a == y for a, (_, y) in zip(p, test)),
        "predictions": p,
    }


if __name__ == "__main__":
    torch.set_num_threads(3)
    results = {}
    for mode in ["fp", "int8", "nf4"]:
        results[mode] = measure(mode)
        print(mode, results[mode], flush=True)
        gc.collect()
    with open("precision.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
