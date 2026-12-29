import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from corpus import data

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"
torch.set_num_threads(6)


class Backbone:
    def __init__(self):
        path = os.getenv("BASE_MODEL", MODEL)
        self.tok = AutoTokenizer.from_pretrained(
            path, revision=REV, padding_side="left"
        )
        self.lm = (
            AutoModelForCausalLM.from_pretrained(
                path, revision=REV, dtype=torch.float32
            )
            .eval()
            .requires_grad_(False)
        )
        ids = [self.tok.encode(c, add_special_tokens=False) for c in "ABCDEF"]
        assert all(len(i) == 1 for i in ids)
        self.head = self.lm.lm_head.weight[[i[0] for i in ids]]
        norm = self.lm.model.norm
        self.scale = norm.weight
        self.eps = norm.variance_epsilon

    @torch.no_grad()
    def features(self, texts, instruction=None):
        prompts = [
            self.tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            instruction
                            if instruction is not None
                            else "문의 분류. A 송금 오류 B 카드 분실 C 환불 D 로그인 E 이체 한도 F 위험 또는 기타. 알파벳 하나만 답하세요.\n"
                        )
                        + s,
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in texts
        ]
        batch = self.tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        )
        # Cache the exact inputs to the low-rank branch and final RMSNorm.
        saved = []

        def capture(module, args):
            saved.append(args[0][:, -1].clone())

        hooks = [
            m.register_forward_pre_hook(capture)
            for m in (self.lm.model.layers[-1].mlp.down_proj, self.lm.model.norm)
        ]
        try:
            hidden = self.lm.model(**batch, use_cache=False).last_hidden_state[:, -1]
        finally:
            for h in hooks:
                h.remove()
        torch.testing.assert_close(
            logits(saved[1], self.scale, self.head, self.eps),
            hidden @ self.head.T,
            atol=1e-4,
            rtol=1e-4,
        )
        return saved


def logits(h, scale, head, eps):
    return (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * scale) @ head.T


if __name__ == "__main__":
    net = Backbone()
    rows = [row for group in data() for row in group]
    start = time.perf_counter()
    parts = []
    for i in range(0, len(rows), 12):
        parts.append(net.features([s for s, _ in rows[i : i + 12]]))
        print(i, round(time.perf_counter() - start, 2), flush=True)
    x, h = map(torch.cat, zip(*parts))
    torch.save(
        {
            "x": x,
            "h": h,
            "scale": net.scale.clone(),
            "head": net.head,
            "eps": net.eps,
            "rows": rows,
            "revision": REV,
            "seconds": time.perf_counter() - start,
        },
        "cache.pt",
    )
