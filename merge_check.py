"""Verify the model used for export before running vLLM on a GPU."""

import json

import torch

from backbone import Backbone, logits
from engine import checkpoint
from experiment import Adapter
from pairs import groups


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    n = Backbone()
    m = Adapter()
    m.load_state_dict(checkpoint()["state"])
    texts = [s for s, _ in groups()[-1]]
    x, h = n.features(texts)
    baseline = logits(m(x, h), n.scale, n.head, n.eps)
    n.lm.model.layers[-1].mlp.down_proj.weight.add_(m.b.weight @ m.a.weight)
    _, merged = n.features(texts)
    result = logits(merged, n.scale, n.head, n.eps)
    torch.testing.assert_close(baseline, result, atol=1e-4, rtol=1e-4)
    summary = {
        "n": len(texts),
        "matched": int((baseline.argmax(1) == result.argmax(1)).sum()),
        "max_abs_delta": float((baseline - result).abs().max()),
    }
    print(summary)
    with open("merge-result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
