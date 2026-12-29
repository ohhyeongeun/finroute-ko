import torch

from backbone import REV, Backbone
from pairs import groups

NF = torch.tensor(
    [
        -1.0,
        -0.6961928,
        -0.52507305,
        -0.3949175,
        -0.28444138,
        -0.18477343,
        -0.09105004,
        0.0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.33791524,
        0.44070983,
        0.562617,
        0.72295684,
        1.0,
    ]
)


def pack(w):
    x = w.reshape(-1, 64)
    scales = x.abs().amax(1, keepdim=True).clamp_min(1e-12)
    codes = torch.bucketize(x / scales, (NF[1:] + NF[:-1]) / 2).byte()
    return codes[:, ::2] * 16 + codes[:, 1::2], scales


def unpack(p, s):
    return NF[torch.stack([p // 16, p % 16], 2).long().reshape(-1, 64)] * s


@torch.no_grad()
def quantize(n):
    for layer in n.lm.model.layers.modules():
        if isinstance(layer, torch.nn.Linear):
            w = layer.weight
            w.copy_(unpack(*pack(w)).view_as(w))


@torch.no_grad()
def main():
    n = Backbone()
    dataset = [row for split in groups() for row in split]
    for mode in ["fp", "nf4"]:
        if mode == "nf4":
            quantize(n)
        parts = []
        for i in range(0, len(dataset), 16):
            parts.append(n.features([s for s, _ in dataset[i : i + 16]]))
            print(mode, i, flush=True)
        x, h = map(torch.cat, zip(*parts))
        torch.save((REV, dataset, x, h, n.scale.clone(), n.head, n.eps), mode + ".pt")


if __name__ == "__main__":
    main()
