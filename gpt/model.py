"""GPT decoder with learned positions, exact GELU, pre-LayerNorm and a tied output head."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from main import PairAttention, CyclicAttention


def counts(c, arm):
    d, l = c["width"], c["layers"]
    m = int(arm == "mha")
    return (
        (c["vocab"] + c["context"]) * d + 2 * d + l * ((11 + m) * d * d + (12 + m) * d),
        (1 + m) * l * d * (d + 1),
    )


class Block(nn.Module):
    def __init__(self, c, attention):
        super().__init__()
        d = c["width"]
        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.att = attention(
            d, c["heads"], bias=True, causal=True, use_rope=False, packed=True
        )
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.up = nn.Linear(d, 4 * d)
        self.down = nn.Linear(4 * d, d)

    def forward(self, x):
        x = x + self.att(self.ln1(x))
        return x + self.down(F.gelu(self.up(self.ln2(x)), approximate="none"))


class GPT(nn.Module):
    def __init__(self, c, attention, device="cpu", dtype=torch.float32, seed=1337):
        super().__init__()
        if attention not in (PairAttention, CyclicAttention):
            raise ValueError("The GPT table compares MHA and plain Cyclic only")
        self.c = dict(c)
        self.arm = "mha" if attention is PairAttention else "cyclic"
        dev = torch.device(device)
        d = c["width"]
        with torch.device(dev):
            self.wte = nn.Embedding(c["vocab"], d)
            self.wpe = nn.Embedding(c["context"], d)
            self.blocks = nn.ModuleList(Block(c, attention) for _ in range(c["layers"]))
            self.final = nn.LayerNorm(d, eps=1e-5)
        if dtype != torch.float32:
            self.to(dtype=dtype)
        if dev.type != "meta":
            self.initialize(seed)

    @torch.no_grad()
    def initialize(self, seed):
        def fill(w, stream, std=0.02):
            g = torch.Generator(device=w.device)
            g.manual_seed(seed + stream)
            w.normal_(0, std, generator=g)

        for m in self.modules():
            if isinstance(m, nn.Linear) and m.bias is not None:
                m.bias.zero_()
        fill(self.wte.weight, 1)
        fill(self.wpe.weight, 2)
        scale = 0.02 / math.sqrt(2 * self.c["layers"])
        for i, b in enumerate(self.blocks):
            s = 100 + 10 * i
            d = self.c["width"]
            w = b.att.proj.weight
            fill(w[:d], s)
            fill(w[-d:], s + 2)
            if self.arm == "mha":
                fill(w[d : 2 * d], s + 1)
            fill(b.att.out.weight, s + 3, scale)
            fill(b.up.weight, s + 4)
            fill(b.down.weight, s + 5, scale)

    def forward(self, x):
        if x.ndim != 2 or not 1 <= x.shape[1] <= self.c["context"]:
            raise ValueError("Invalid GPT input geometry")
        h = self.wte(x) + self.wpe(torch.arange(x.shape[1], device=x.device))[None]
        for block in self.blocks:
            h = block(h)
        return F.linear(self.final(h), self.wte.weight)


def loss_of(model, x, y, reduction="mean"):
    z = model(x)
    return F.cross_entropy(
        z.reshape(-1, z.shape[-1]).float(), y.reshape(-1), reduction=reduction
    )
