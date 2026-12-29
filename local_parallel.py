"""Two CPU replicas with explicit gradient averaging over shared tensors."""

import json

import torch
import torch.multiprocessing as mp

from backbone import REV, logits
from experiment import Adapter
from pairs import groups


def worker(rank, shared, losses, barrier):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    rev, ds, x, h, scale, head, eps = torch.load("fp.pt", weights_only=True)
    train = groups()[0]
    assert rev == REV and ds[: len(train)] == train
    ids = torch.arange(rank, len(train), 2)
    y = torch.tensor([label for _, label in train])[ids]
    m = Adapter()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for step in range(20):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            logits(m(x[ids], h[ids]), scale, head, eps), y
        )
        loss.backward()
        losses[rank, step] = loss.item()
        for p, buf in zip(m.parameters(), shared):
            buf[rank].copy_(p.grad)
        barrier.wait(timeout=90)
        for p, buf in zip(m.parameters(), shared):
            p.grad.copy_(buf.mean(0))
        barrier.wait(timeout=90)
        opt.step()
    for p, buf in zip(m.parameters(), shared):
        buf[rank].copy_(p.detach())


if __name__ == "__main__":
    torch.set_num_threads(1)
    m = Adapter()
    shared = [torch.zeros(2, *p.shape).share_memory_() for p in m.parameters()]
    losses = torch.zeros(2, 20).share_memory_()
    mp.spawn(
        worker, args=(shared, losses, mp.get_context("spawn").Barrier(2)), nprocs=2
    )
    for p, buf in zip(m.parameters(), shared):
        torch.testing.assert_close(buf[0], buf[1], rtol=0, atol=0)
        p.detach().copy_(buf[0])
    torch.save(m.state_dict(), "local-parallel.pt")
    with open("local-result.json", "w", encoding="utf-8") as f:
        json.dump(
            {"replicas": 2, "equal": True, "losses": losses.mean(0).tolist()},
            f,
            indent=2,
        )
