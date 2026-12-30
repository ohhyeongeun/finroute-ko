"""Optional offline vLLM engine for the merged FP32 adapter."""

import torch

from backbone import REV, Backbone
from policy import recall


def checkpoint():
    c = torch.load("fp_sft90.pt", weights_only=True)
    if c["revision"] != REV or c["mode"] != "fp":
        raise ValueError("wrong checkpoint")
    return c


@torch.no_grad()
def export():
    n = Backbone()
    state = checkpoint()["state"]
    n.lm.model.layers[-1].mlp.down_proj.weight.add_(
        state["b.weight"] @ state["a.weight"]
    )
    n.lm.save_pretrained("runtime/merged")
    n.tok.save_pretrained("runtime/merged")


class VllmRouter:
    def __init__(self, policy=recall):
        from vllm import LLM, SamplingParams

        self.net = LLM(model="runtime/merged", max_model_len=1024, dtype="auto")
        self.tok = self.net.get_tokenizer()
        self.ids = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEF"]
        self.params = SamplingParams(
            max_tokens=1, temperature=1, logprobs=6, allowed_token_ids=self.ids
        )
        self.policy = policy()

    def route(self, s):
        if not s.strip() or len(s) > 200 or "<|" in s:
            return "review", "invalid"
        if self.policy.risky([s])[0]:
            return "review", "risk"
        prompt = self.tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "문의 분류. A 송금 오류 B 카드 분실 C 환불 D 로그인 E 이체 한도 F 위험 또는 기타. 알파벳 하나만 답하세요.\n"
                    + s,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        result = (
            self.net.generate([prompt], self.params, use_tqdm=False)[0]
            .outputs[0]
            .logprobs[0]
        )
        if not all(i in result for i in self.ids):
            return "review", "missing_scores"
        p = torch.tensor([result[i].logprob for i in self.ids]).softmax(0)
        return self.policy.classify(s, p.tolist())


if __name__ == "__main__":
    export()
