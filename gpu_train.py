"""CUDA training or one CPU smoke step. Train rank-8 LoRA on the last projection of a resident NF4 base."""

import json
import os
import time

import torch

from backbone import MODEL, REV
from pairs import groups


def main():
    smoke = os.getenv("CPU_SMOKE") == "1"
    device = "cpu" if smoke else "cuda"
    if not smoke and not torch.cuda.is_available():
        raise SystemExit("CUDA required for resident NF4 training")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(7)
    path = os.getenv("BASE_MODEL", MODEL)
    tok = AutoTokenizer.from_pretrained(path, revision=REV, padding_side="left")
    dtype = (
        torch.float32
        if smoke
        else torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        path,
        revision=REV,
        device_map={"": "cpu" if smoke else 0},
        quantization_config=config,
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    net = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=8,
            target_modules=["model.layers.23.mlp.down_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in "ABCDEF"]

    def batch(rows):
        prompts = [
            tok.apply_chat_template(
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
            for s, _ in rows
        ]
        inputs = tok(
            prompts, padding=True, return_tensors="pt", add_special_tokens=False
        ).to(device)
        return net(**inputs, use_cache=False, logits_to_keep=1).logits[
            :, -1, ids
        ].float(), torch.tensor([y for _, y in rows], device=device)

    train, val, test, pairs = groups()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.001)
    net.train()
    for _ in range(3):
        order = torch.randperm(len(train)).tolist()
        if smoke:
            order = order[:2]
        for i in range(0, len(order), 8):
            z, y = batch([train[j] for j in order[i : i + 8]])
            loss = torch.nn.functional.cross_entropy(z, y)
            opt.zero_grad()
            loss.backward()
            if smoke:
                import bitsandbytes as bnb

                count = sum(isinstance(mod, bnb.nn.Linear4bit) for mod in net.modules())
                params = [p for p in net.parameters() if p.requires_grad]
                before = [p.clone().detach() for p in params]
            opt.step()
            if smoke:
                delta = sum(
                    float((p.detach() - q).abs().sum()) for p, q in zip(params, before)
                )
                assert count > 0 and torch.isfinite(loss) and delta > 0
                print(
                    json.dumps(
                        {
                            "device": device,
                            "layers4bit": count,
                            "loss": loss.item(),
                            "change_l1": delta,
                            "trainable": sum(p.numel() for p in params),
                        }
                    )
                )
                return
    net.eval()
    net.save_pretrained("gpu-adapter")
    report = {}
    with torch.no_grad():
        for name, split in [("val", val), ("test", test), ("pairs", pairs)]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            hits = 0
            for i in range(0, len(split), 8):
                z, y = batch(split[i : i + 8])
                hits += int((z.argmax(1) == y).sum())
            report[name] = {
                "correct": hits,
                "n": len(split),
                "seconds": time.perf_counter() - start,
            }
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(report))


if __name__ == "__main__":
    main()
