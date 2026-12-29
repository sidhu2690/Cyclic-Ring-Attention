import torch
from torch import nn
from main import FastCyclicAttention
from common.models import RMSNorm, TransformerBlock


class Inertial(nn.Module):
    def __init__(self, arm, d, h, layers=2):
        super().__init__()
        self.embedding = nn.Linear(8 * 9, d)
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, h, d * 4, arm, causal=False) for _ in range(layers)]
        )
        self.norm = RMSNorm(d)
        self.out = nn.Linear(d, 6)
        self.apply(self.initialize)
        nn.init.normal_(self.cls, std=0.02)
        for b in self.blocks:
            if isinstance(b.attention, FastCyclicAttention):
                b.attention.reset_anchor()

    @staticmethod
    def initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (128, 9):
            raise ValueError("expected 128 x 9 inertial sequence")
        y = self.embedding(x.reshape(x.shape[0], 16, 72))
        y = torch.cat((self.cls.expand(y.shape[0], -1, -1), y), dim=1)
        for b in self.blocks:
            y = b(y)
        return self.out(self.norm(y)[:, 0])

    def update_fast_cycle(self):
        for b in self.blocks:
            if isinstance(b.attention, FastCyclicAttention):
                b.attention.update_gate()

    def qk_parameter_count(self):
        return sum(b.attention.qk_parameter_count() for b in self.blocks)
