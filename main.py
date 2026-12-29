"""Pair, next-head Cyclic, and FastCyclic attention. Paper model: e1870b653902c0a1ff4dd52f7098a4a61586e244."""

import torch
from torch import nn
from torch.nn import functional as F


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cosine, sine):
    cosine = cosine.to(dtype=x.dtype)
    sine = sine.to(dtype=x.dtype)
    return x * cosine + rotate_half(x) * sine


def rope_cache(sequence_length, head_dimension, device, base=10000.0):
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if head_dimension % 2 != 0:
        raise ValueError("head_dimension must be even for split-half RoPE")
    positions = torch.arange(sequence_length, device=device, dtype=torch.float32)
    inverse_frequency = torch.arange(
        0, head_dimension, 2, device=device, dtype=torch.float32
    )
    inverse_frequency = 1.0 / (base ** (inverse_frequency / head_dimension))
    angles = torch.outer(positions, inverse_frequency)
    cosine = torch.cos(angles).repeat(1, 2)[None, None, :, :]
    sine = torch.sin(angles).repeat(1, 2)[None, None, :, :]
    return cosine, sine


class RoleGradientTracker:
    def __init__(self, n_heads):
        self.n_heads = n_heads
        self.query_norms = torch.zeros(n_heads)
        self.key_norms = torch.zeros(n_heads)
        self.count = 0

    def record(self, role, norms):
        norms = norms.detach().float().cpu()
        if role == "query":
            self.query_norms.add_(norms.square())
        elif role == "key":
            self.key_norms.add_(norms.square())
        else:
            raise ValueError(f"unknown role: {role}")
        self.count += 1

    def reset(self):
        self.query_norms.zero_()
        self.key_norms.zero_()
        self.count = 0

    def mean_norms(self):
        if self.count == 0:
            return self.query_norms, self.key_norms
        return (
            (self.query_norms / self.count).clamp_min(0).sqrt(),
            (self.key_norms / self.count).clamp_min(0).sqrt(),
        )


class _RoleView(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, inputs, tracker, role):
        ctx.save_for_backward(inputs)
        ctx.tracker = tracker
        ctx.role = role
        return hidden

    @staticmethod
    def backward(ctx, gradient):
        (inputs,) = ctx.saved_tensors
        if ctx.tracker is not None:
            with torch.no_grad():
                weight_gradient = torch.einsum(
                    "btd,bthk->hkd", inputs.float(), gradient.float()
                )
                norms = weight_gradient.norm(dim=(1, 2))
                ctx.tracker.record(ctx.role, norms)
        return gradient, None, None, None


class _AnchorGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, anchor, gamma):
        return anchor + gamma * (weight - anchor)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None, None


class _AttentionCore(nn.Module):
    def __init__(self, d_model, n_heads, dropout, causal, use_rope, packed):
        super().__init__()
        if n_heads < 1 or d_model % n_heads:
            raise ValueError("Width must be divisible by the head count")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dimension = d_model // n_heads
        self.dropout = dropout
        self.causal = causal
        self.use_rope = use_rope
        self.packed = packed

    def heads(self, x):
        return x.reshape(*x.shape[:2], self.n_heads, self.head_dimension)

    def forward(self, inputs, key_mask=None):
        batch, sequence, _ = inputs.shape
        query, key, value = self.project(inputs)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        if self.use_rope:
            cosine, sine = rope_cache(sequence, self.head_dimension, inputs.device)
            query = apply_rope(query, cosine, sine).to(inputs.dtype)
            key = apply_rope(key, cosine, sine).to(inputs.dtype)
        value = value.transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal,
            attn_mask=key_mask,
        )
        attended = (
            attended.transpose(1, 2).contiguous().view(batch, sequence, self.d_model)
        )
        return (self.out if self.packed else self.output)(attended)


class PairAttention(_AttentionCore):
    """Independent query and key parameters. GPT packs Q/K/V into one matrix multiply."""

    def __init__(
        self,
        d_model,
        n_heads,
        dropout=0.0,
        causal=True,
        use_rope=True,
        bias=False,
        packed=False,
    ):
        super().__init__(d_model, n_heads, dropout, causal, use_rope, packed)
        if packed:
            self.proj = nn.Linear(d_model, 3 * d_model, bias=bias)
            self.out = nn.Linear(d_model, d_model, bias=bias)
        else:
            self.query = nn.Linear(d_model, d_model, bias=bias)
            self.key = nn.Linear(d_model, d_model, bias=bias)
            self.value = nn.Linear(d_model, d_model, bias=bias)
            self.output = nn.Linear(d_model, d_model, bias=bias)

    def qk_parameter_count(self):
        return 2 * self.d_model**2

    def project(self, inputs):
        if self.packed:
            q, k, v = self.proj(inputs).split(self.d_model, dim=-1)
        else:
            q, k, v = self.query(inputs), self.key(inputs), self.value(inputs)
        return self.heads(q), self.heads(k), self.heads(v)


class CyclicAttention(_AttentionCore):
    """Head h takes keys from its next head at the same token position."""

    def __init__(
        self,
        d_model,
        n_heads,
        dropout=0.0,
        causal=True,
        role_tracker=None,
        use_rope=True,
        bias=False,
        packed=False,
    ):
        super().__init__(d_model, n_heads, dropout, causal, use_rope, packed)
        self.role_tracker = role_tracker
        if packed:
            self.proj = nn.Linear(d_model, 2 * d_model, bias=bias)
            self.out = nn.Linear(d_model, d_model, bias=bias)
        else:
            self.query_key = nn.Linear(d_model, d_model, bias=bias)
            self.value = nn.Linear(d_model, d_model, bias=bias)
            self.output = nn.Linear(d_model, d_model, bias=bias)
            nn.init.normal_(self.query_key.weight, std=0.02)
            if self.query_key.bias is not None:
                nn.init.zeros_(self.query_key.bias)

    def qk_parameter_count(self):
        return self.d_model**2

    def project(self, inputs):
        if self.packed:
            shared, v = self.proj(inputs).split(self.d_model, dim=-1)
        else:
            shared, v = self.query_key(inputs), self.value(inputs)
        q = self.heads(shared)
        ks = q
        if self.role_tracker is not None:
            q = _RoleView.apply(q, inputs, self.role_tracker, "query")
            ks = _RoleView.apply(ks, inputs, self.role_tracker, "key")
        return q, torch.roll(ks, shifts=-1, dims=2), self.heads(v)


class FastCyclicAttention(CyclicAttention):
    def __init__(
        self, d_model, n_heads, dropout=0.0, causal=True, use_rope=True, bias=False
    ):
        tracker = RoleGradientTracker(n_heads)
        super().__init__(
            d_model,
            n_heads,
            dropout=dropout,
            causal=causal,
            role_tracker=tracker,
            use_rope=use_rope,
            bias=bias,
        )
        self.tracker = tracker
        self.register_buffer("anchor", torch.zeros_like(self.query_key.weight))
        self.register_buffer("gate_gamma", torch.ones((), dtype=torch.float32))
        self.register_buffer("gate_signal", torch.zeros((), dtype=torch.float32))
        self.register_buffer("gate_peak", torch.zeros((), dtype=torch.float32))
        self.register_buffer("gate_step", torch.zeros((), dtype=torch.long))
        self.reset_anchor()
        self.gamma_max = 1.55
        self.sigma = 0.35
        self.warmup_start = 5
        self.warmup_end = 20

    def qk_parameter_count(self):
        return self.query_key.weight.numel()

    def effective_query_key(self):
        gamma = self.gate_gamma.to(dtype=self.query_key.weight.dtype)
        return _AnchorGate.apply(self.query_key.weight, self.anchor, gamma)

    @torch.no_grad()
    def reset_anchor(self):
        self.anchor.copy_(self.query_key.weight.detach())
        self.gate_gamma.fill_(1.0)
        self.gate_signal.zero_()
        self.gate_peak.zero_()
        self.gate_step.zero_()
        self.tracker.reset()

    def project(self, inputs):
        batch, sequence, _ = inputs.shape
        query_key = self.effective_query_key()
        shared = F.linear(inputs, query_key, self.query_key.bias).view(
            batch, sequence, self.n_heads, self.head_dimension
        )
        query = _RoleView.apply(shared, inputs, self.tracker, "query")
        key_source = _RoleView.apply(shared, inputs, self.tracker, "key")
        key = torch.roll(key_source, shifts=-1, dims=2)
        value = self.value(inputs).view(
            batch, sequence, self.n_heads, self.head_dimension
        )
        return query, key, value

    @torch.no_grad()
    def update_gate(self):
        step = int(self.gate_step.item()) + 1
        self.gate_step.fill_(step)
        if self.tracker.count == 0:
            return
        query, key = self.tracker.mean_norms()
        query = query.to(self.gate_signal.device)
        key = key.to(self.gate_signal.device)
        ratio = torch.log((key + 1e-12) / (query + 1e-12))
        signal = ratio.pow(2).mean().sqrt()
        if step == 1:
            self.gate_signal.copy_(signal)
        else:
            self.gate_signal.mul_(0.8).add_(signal, alpha=0.2)
        if step >= self.warmup_end:
            self.gate_peak.copy_(torch.maximum(self.gate_peak, self.gate_signal))
        peak = self.gate_peak if step >= self.warmup_end else self.gate_signal
        warmup = min(
            1.0,
            max(
                0.0,
                (step - self.warmup_start) / float(self.warmup_end - self.warmup_start),
            ),
        )
        target = 1.0 + warmup * (self.gamma_max - 1.0) * torch.exp(
            -peak.square() / (2.0 * self.sigma * self.sigma)
        )
        current = self.gate_gamma
        alpha = 0.1 if target > current else 0.015
        self.gate_gamma.mul_(1.0 - alpha).add_(target, alpha=alpha)
        self.tracker.reset()

    def gate_state(self):
        return {
            "gamma": float(self.gate_gamma.item()),
            "signal": float(self.gate_signal.item()),
            "peak": float(self.gate_peak.item()),
            "step": int(self.gate_step.item()),
        }


ATTENTION = {
    "mha": PairAttention,
    "cyclic": CyclicAttention,
    "fastcyclic": FastCyclicAttention,
}


def attention_name(name):
    key = "mha" if name == "pair" else name
    if key not in ATTENTION:
        raise ValueError(f"Unknown attention variant: {name}")
    return key


def make_attention(
    kind, d_model, n_heads, dropout=0.0, causal=True, use_rope=True, bias=False
):
    cls = ATTENTION[attention_name(kind)] if isinstance(kind, str) else kind
    if cls not in ATTENTION.values():
        raise ValueError("Expected an attention implementation from main.py")
    return cls(
        d_model, n_heads, dropout=dropout, causal=causal, use_rope=use_rope, bias=bias
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(
        description="Try one attention layer on a small CPU tensor."
    )
    cli.add_argument(
        "--attention", choices=["mha", "pair", "cyclic", "fastcyclic"], default="cyclic"
    )
    cli.add_argument("--width", type=int, default=64)
    cli.add_argument("--heads", type=int, default=4)
    cli.add_argument("--length", type=int, default=8)
    a = cli.parse_args()
    torch.manual_seed(0)
    layer = make_attention(a.attention, a.width, a.heads).eval()
    with torch.no_grad():
        y = layer(torch.zeros(1, a.length, a.width))
    print(
        type(layer).__name__,
        "output shape",
        tuple(y.shape),
        "query/key weights",
        layer.qk_parameter_count(),
    )
