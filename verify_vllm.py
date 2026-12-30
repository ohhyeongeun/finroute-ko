"""Compare the vLLM route on a GPU with the recorded CPU probabilities and decisions."""

import argparse
import json
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

from confirm2 import confirm2_cases
from confirm3 import confirm3_cases
from confirm4 import confirm4_cases
from confirm5 import confirm5_cases
from confirm6 import confirm6_cases
from corpus import LABELS
from engine import VllmRouter
from policy import denial, normal

NEW = "normal-result.json", "normal-scores.json"
# policy, output, then (set, requests, recorded decisions, recorded probabilities)
RUNS = {
    "normal": (
        normal,
        "vllm-normal-result.json",
        (
            ("confirm4", confirm4_cases, *NEW),
            ("confirm5", confirm5_cases, *NEW),
            ("confirm6", confirm6_cases, *NEW),
        ),
    ),
    "denial": (
        denial,
        "vllm-result.json",
        (
            ("confirm2", confirm2_cases, "denial-result.json", "denial-scores.json"),
            ("confirm3", confirm3_cases, "recheck-result.json", "recheck-scores.json"),
        ),
    ),
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def quantile(values, q):
    return sorted(values)[min(len(values) - 1, int(q * len(values)))]


def write_cache(key, value, key_cache, value_cache, slots, *_):
    """Torch version of vLLM's reshape_and_cache for GPUs its kernels leave out."""
    keep = slots.flatten() >= 0
    slots = slots.flatten()[keep].long()
    block, offset = slots // key_cache.shape[3], slots % key_cache.shape[3]
    key_cache[block, :, :, offset] = key[keep].view(-1, *key_cache.shape[1:3], 8)
    value_cache[block, :, :, offset] = value[keep]


def patch_old_gpu():
    """vLLM 0.9.2 ships no kernels below compute capability 7.0 (GTX 10 series)."""
    if torch.cuda.get_device_capability()[0] >= 7:
        return False
    import vllm
    from vllm.attention.ops.paged_attn import PagedAttention
    from vllm.model_executor.custom_op import CustomOp

    CustomOp.dispatch_forward = lambda self: self.forward_native
    PagedAttention.write_to_paged_cache = staticmethod(write_cache)
    # Only one token is generated, so the decode graphs are never needed.
    vllm.LLM = partial(vllm.LLM, enforce_eager=True)
    return True


def records(sets):
    texts, want, scores = [], [], []
    for name, cases, result, stored in sets:
        texts += [text for _, text, _, _ in cases()]
        want += load(result)["sets"][name]["chosen"]["predictions"]
        p = load(stored)["scores"][name]
        scores += p.get("chosen", p)["lora"]
    return texts, want, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=RUNS, default="normal")
    policy, output, sets = RUNS[parser.parse_args().policy]
    patched = patch_old_gpu()
    router = VllmRouter(policy)
    router.route("준비 요청입니다")
    captured = []
    classify = router.policy.classify

    def capture(text, p):
        captured.append(p)
        return classify(text, p)

    router.policy.classify = capture
    texts, want, scores = records(sets)
    errors, deltas, times, reasons = [], [], [], {}
    for text, expected, p in zip(texts, want, scores, strict=True):
        captured.clear()
        start = time.perf_counter()
        label, reason = router.route(text)
        times.append((time.perf_counter() - start) * 1000)
        reasons[reason] = reasons.get(reason, 0) + 1
        if captured:
            deltas.append(max(abs(a - b) for a, b in zip(captured[0], p, strict=True)))
        if label != LABELS[expected]:
            errors.append(
                {
                    "text": text,
                    "got": label,
                    "reason": reason,
                    "want": LABELS[expected],
                    "probability_delta": deltas[-1] if captured else None,
                }
            )
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "vllm": version("vllm"),
        "torch_replacements": patched,
        "n": len(texts),
        "matched": len(texts) - len(errors),
        "reasons": reasons,
        "scored_by_model": len(deltas),
        "max_abs_probability_delta": max(deltas, default=None),
        "p50_ms": quantile(times, 0.5),
        "p95_ms": quantile(times, 0.95),
        "errors": errors,
    }
    Path(output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
