"""Shard the trainable adapter. Frozen features produced by features_v3.py."""

import argparse
import json
import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from backbone import REV, logits
from experiment import Adapter
from pairs import groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["fsdp", "deepspeed"], default="fsdp")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    device = (
        torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        rev, ds, x, h, scale, head, eps = torch.load("fp.pt", weights_only=True)
        train = groups()[0]
        assert rev == REV and ds[: len(train)] == train and len(train) % world == 0
        ids = torch.arange(rank, len(train), world)
        x, h, scale, head = [a.to(device) for a in (x[ids], h[ids], scale, head)]
        y = torch.tensor([label for _, label in train], device=device)[ids.to(device)]
        model = Adapter().to(device)
        if args.engine == "fsdp":
            model = FSDP(model, device_id=device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.003)
        else:
            import deepspeed

            model, opt, _, _ = deepspeed.initialize(
                model=model,
                optimizer=torch.optim.AdamW(model.parameters(), lr=0.003),
                config={
                    "train_micro_batch_size_per_gpu": len(ids),
                    "zero_optimization": {"stage": 2},
                    "zero_allow_untested_optimizer": True,
                },
                dist_init_required=False,
            )
        losses = []
        for _ in range(args.steps):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                logits(model(x, h), scale, head, eps), y
            )
            if args.engine == "fsdp":
                loss.backward()
                opt.step()
            else:
                model.backward(loss)
                model.step()
            avg = loss.detach().clone()
            dist.all_reduce(avg)
            losses.append(float(avg / world))
        if args.engine == "fsdp":
            with FSDP.summon_full_params(model, rank0_only=True, writeback=False):
                if rank == 0:
                    torch.save(model.module.state_dict(), "distributed.pt")
        else:
            model.save_checkpoint("runtime/zero")
        if rank == 0:
            report = {
                "world": world,
                "engine": args.engine,
                "device": device.type,
                "samples": len(train),
                "losses": losses,
            }
            with open("dist-result.json", "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(report)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
