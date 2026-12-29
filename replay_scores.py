"""Optional fresh LoRA run. Synthetic inputs only, no persisted user text."""

import hashlib
import json
import time
from pathlib import Path

from challenge import cases
from corpus import data
from scenarios import rows


def inputs():
    return {
        "legacy": [s for s, _ in data()[2]],
        "validation": [s for s, _, _ in rows(1)],
        "v02": [s for s, _, _ in rows(2)],
        "challenge": [s for _, s, _, _ in cases()],
    }


def fingerprint():
    return hashlib.sha256(json.dumps(inputs(), ensure_ascii=False).encode()).hexdigest()


def main():
    import torch

    from backbone import REV, logits
    from predict import Router

    torch.set_num_threads(2)
    router = Router()
    n = router.net

    @torch.no_grad()
    def score(text):
        start = time.perf_counter_ns()
        p = (
            logits(router.model(*n.features([text])), n.scale, n.head, n.eps)
            .softmax(1)[0]
            .tolist()
        )
        return p, (time.perf_counter_ns() - start) / 1e6

    score("가상 문의입니다")
    result = {
        "inputs": fingerprint(),
        "revision": REV,
        "threshold": router.t,
        "adapter": hashlib.sha256(Path("adapter.pt").read_bytes()).hexdigest(),
        "threads": torch.get_num_threads(),
        "scores": {},
    }
    for key, texts in inputs().items():
        result["scores"][key] = [score(s) for s in texts]
        print(key, len(texts), flush=True)
    Path("replay-v02.json").write_text(
        json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
