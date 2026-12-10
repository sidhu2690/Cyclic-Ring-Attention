#!/usr/bin/env python3
"""
Reference PyTorch implementation for:
"Your Query Is My Key: Halving Attention Parameters via Cross-Head Cyclic Rings"
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. BUILDING BLOCKS: SplitHalfRoPE, RMSNorm, SwiGLU
# =====================================================================

class SplitHalfRoPE(nn.Module):
    """Split-half Rotary Position Embedding (Su et al., 2021)."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for SplitHalfRoPE, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, dh)
        T = x.size(-2)
        if T > self.cos_cached.size(-2):
            self._build_cache(T)
        cos = self.cos_cached[:, :, :T, :].to(x.dtype)
        sin = self.sin_cached[:, :, :T, :].to(x.dtype)
        return (x * cos) + (self._rotate_half(x) * sin)


class RMSNorm(nn.Module):
    """
    Root-Mean-Square Layer Normalization (Zhang & Sennrich, 2020).
    affine=False by default so parameter counts match the paper to the last digit.
    """

    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(norm + self.eps).to(x.dtype)
        return out if self.weight is None else out * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer, 2020)."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# =====================================================================
# 2. ATTENTION WIRINGS: Pair, Cyclic Ring, and FastCyclic
# =====================================================================

class PairAttention(nn.Module):
    """Standard multi-head attention with independent Q and K projections (2 * D^2 QK params)."""

    kind = "pair"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: Optional[int] = None,
        seq_len: int = 2048,
        rope_theta: float = 10000.0,
        causal: bool = True,
    ):
        super().__init__()
        head_dim = head_dim or (d_model // n_heads)
        assert n_heads * head_dim == d_model, "n_heads * head_dim must equal d_model"
        self.d_model, self.H, self.dh = d_model, n_heads, head_dim
        self.causal = causal

        self.wq = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.rope = SplitHalfRoPE(head_dim, max_seq_len=max(seq_len, 2048), theta=rope_theta)

    def qk_parameters(self) -> int:
        return self.wq.weight.numel() + self.wk.weight.numel()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.rope(self.wq(x).view(B, T, self.H, self.dh).transpose(1, 2))
        k = self.rope(self.wk(x).view(B, T, self.H, self.dh).transpose(1, 2))
        v = self.wv(x).view(B, T, self.H, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


class CyclicAttention(nn.Module):
    """
    Cross-head cyclic ring attention (Section V, Eq. 11):
        S_h = (1 / sqrt(d_h)) * R(X W_h) R(X W_{(h+1) mod H})^T
    Uses 1 projection per head (1 * D^2 QK params, -50% vs PairAttention).
    """

    kind = "cyclic"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: Optional[int] = None,
        seq_len: int = 2048,
        rope_theta: float = 10000.0,
        causal: bool = True,
    ):
        super().__init__()
        head_dim = head_dim or (d_model // n_heads)
        assert n_heads * head_dim == d_model and n_heads >= 2
        self.d_model, self.H, self.dh = d_model, n_heads, head_dim
        self.causal = causal

        self.w_qk = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.rope = SplitHalfRoPE(head_dim, max_seq_len=max(seq_len, 2048), theta=rope_theta)

    def qk_parameters(self) -> int:
        return self.w_qk.weight.numel()

    def head_queries(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        z = self.w_qk(x).view(B, T, self.H, self.dh).transpose(1, 2)
        return self.rope(z)

    @staticmethod
    def keys_from_queries(z: torch.Tensor) -> torch.Tensor:
        return torch.roll(z, shifts=-1, dims=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.head_queries(x)
        k = self.keys_from_queries(q)
        v = self.wv(x).view(B, T, self.H, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


class _AnchorExtrapolate(torch.autograd.Function):
    """W_eff = W_0 + gamma_bar * (W - W_0); straight-through backward (grad passes at 1x)."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, w0: torch.Tensor, gamma: float) -> torch.Tensor:
        return w0 + gamma * (w - w0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, None, None


class _FastRoleSplit(torch.autograd.Function):
    """
    Measurement-only role split. Backward records the per-head query/key role
    gradient norms on the owning module for the gate, then passes gq + gk through
    unmodified so that with gamma_bar == 1 this is exact CyclicAttention.
    """

    @staticmethod
    def forward(ctx, z: torch.Tensor, attn: "FastCyclicAttention"):
        ctx.attn = attn
        return z.clone(), z.clone()

    @staticmethod
    def backward(ctx, gq: torch.Tensor, gk: torch.Tensor):
        attn = ctx.attn
        if attn._last_x is None:
            return gq + gk, None  # no training-mode forward happened (audit: guard)
        with torch.no_grad():
            H, Dh = attn.H, attn.dh
            if attn.sensor_space == "weight":
                x32 = attn._last_x.float()
                GQ = gq.detach().float().reshape(-1, H * Dh).t() @ x32.reshape(-1, attn.d_model)
                GK = gk.detach().float().reshape(-1, H * Dh).t() @ x32.reshape(-1, attn.d_model)
                n_q = GQ.reshape(H, Dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
                n_k = GK.reshape(H, Dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
            else:
                n_q = gq.detach().float().reshape(-1, H, Dh).norm(dim=(0, 2)).clamp_min(1e-12)
                n_k = gk.detach().float().reshape(-1, H, Dh).norm(dim=(0, 2)).clamp_min(1e-12)
            attn._update_gate(n_q, n_k)
        return gq + gk, None


class FastCyclicAttention(nn.Module):
    """
    FastCycle Attention (Section V-B; 1 * D^2 QK params, 0 extra learnable params).
    Uses ring log-ratio dispersion with an envelope latch and straight-through
    anchor extrapolation: W_eff = W_0 + gamma_bar * (W - W_0).
    """

    kind = "fastcyclic"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: Optional[int] = None,
        seq_len: int = 2048,
        rope_theta: float = 10000.0,
        causal: bool = True,
        gamma_max: float = 1.55,
        sigma: float = 0.35,
        warmup_start: int = 5,
        warmup_len: int = 15,
        beta_up: float = 0.90,
        beta_down: float = 0.985,
        latch: bool = True,
        sensor_space: str = "weight",
    ):
        super().__init__()
        head_dim = head_dim or (d_model // n_heads)
        assert n_heads * head_dim == d_model and n_heads >= 2
        self.d_model, self.H, self.dh = d_model, n_heads, head_dim
        self.causal = causal
        self.gamma_max, self.sigma = gamma_max, sigma
        self.warmup_start, self.warmup_len = warmup_start, warmup_len
        self.beta_up, self.beta_down, self.latch = beta_up, beta_down, latch
        self.sensor_space = sensor_space

        self.w_qk = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.rope = SplitHalfRoPE(head_dim, max_seq_len=max(seq_len, 2048), theta=rope_theta)
        # persistent: the anchor must survive save/load (audit H4: main.py was the
        # last file still shipping the pre-fix gate; now synced with common/core.py)
        self.register_buffer("w0", torch.empty_like(self.w_qk.weight), persistent=True)
        self.reset_gate()

    def reset_gate(self) -> None:
        self._w0_synced = False
        self.gamma_bar = 1.0
        self.delta_bar = 0.0
        self.delta_env = 0.0
        self.step_count = 0
        self._last_x = None

    def gate_state(self):
        """Serialisable mutable gate state (audit H4: checkpoint-safety parity)."""
        return {"gamma_bar": self.gamma_bar, "delta_bar": self.delta_bar,
                "delta_env": self.delta_env, "step_count": self.step_count,
                "w0_synced": self._w0_synced, "w0": self.w0.detach().clone()}

    def load_gate_state(self, st):
        self.gamma_bar = float(st["gamma_bar"])
        self.delta_bar = float(st["delta_bar"])
        self.delta_env = float(st["delta_env"])
        self.step_count = int(st["step_count"])
        self._w0_synced = bool(st["w0_synced"])
        with torch.no_grad():
            self.w0.copy_(st["w0"].to(self.w0.device))

    @torch.no_grad()
    def fold_weights(self):
        """W <- W0 + gamma*(W - W0): the saved net IS the trained net."""
        if not self._w0_synced or abs(self.gamma_bar - 1.0) <= 1e-6:
            return False
        g = float(self.gamma_bar)
        self.w_qk.weight.copy_(self.w0 + g * (self.w_qk.weight - self.w0))
        self.gamma_bar = 1.0
        self._w0_synced = False
        return True

    def qk_parameters(self) -> int:
        return self.w_qk.weight.numel()

    @torch.no_grad()
    def _update_gate(self, n_q: torch.Tensor, n_k: torch.Tensor) -> None:
        self.step_count += 1
        r = n_k / n_q
        delta = float(torch.sqrt(torch.mean(torch.log(r) ** 2)).item())
        self.delta_bar = delta if self.step_count == 1 else 0.8 * self.delta_bar + 0.2 * delta

        if self.latch and self.step_count >= (self.warmup_start + self.warmup_len):
            self.delta_env = max(self.delta_env, self.delta_bar)
            s = self.delta_env
        else:
            s = self.delta_bar

        if self.warmup_len > 0:
            w_t = max(0.0, min(1.0, (self.step_count - self.warmup_start) / float(self.warmup_len)))
        else:
            w_t = 1.0

        g_val = math.exp(-min((s * s) / (2.0 * self.sigma * self.sigma), 80.0))
        gamma_raw = 1.0 + w_t * (self.gamma_max - 1.0) * g_val
        beta = self.beta_up if gamma_raw >= self.gamma_bar else self.beta_down
        self.gamma_bar = beta * self.gamma_bar + (1.0 - beta) * gamma_raw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        if self.training and not self._w0_synced:
            with torch.no_grad():
                self.w0.copy_(self.w_qk.weight.detach())
                self._w0_synced = True

        # train AND eval must compute the same function (audit H4): w_eff in both modes
        if abs(self.gamma_bar - 1.0) > 1e-6:
            w_eff = _AnchorExtrapolate.apply(self.w_qk.weight, self.w0, self.gamma_bar)
        else:
            w_eff = self.w_qk.weight

        z = F.linear(x, w_eff)
        if self.training and torch.is_grad_enabled():
            self._last_x = x.detach()
            zq, zk = _FastRoleSplit.apply(z, self)
        else:
            zq, zk = z, z

        q = self.rope(zq.view(B, T, self.H, self.dh).transpose(1, 2))
        k = torch.roll(self.rope(zk.view(B, T, self.H, self.dh).transpose(1, 2)), shifts=-1, dims=1)
        v = self.wv(x).view(B, T, self.H, self.dh).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


ATTENTION_REGISTRY = {
    "pair": PairAttention,
    "cyclic": CyclicAttention,
    "fastcyclic": FastCyclicAttention,
    "cyclic_fast": FastCyclicAttention,
}


# =====================================================================
# 3. TRANSFORMER BACKBONE
# =====================================================================

class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_dim: int,
        attn_type: str = "cyclic_fast",
        norm_affine: bool = False,
        **kwargs,
    ):
        super().__init__()
        if attn_type not in ATTENTION_REGISTRY:
            raise ValueError(f"Unknown attn_type: {attn_type}")
        self.attn_norm = RMSNorm(d_model, affine=norm_affine)
        self.attn = ATTENTION_REGISTRY[attn_type](d_model=d_model, n_heads=n_heads, **kwargs)
        self.ff_norm = RMSNorm(d_model, affine=norm_affine)
        self.ff = SwiGLU(d_model, ff_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ff(self.ff_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        ff_dim: int = 1024,
        num_classes: Optional[int] = None,
        attn_type: str = "cyclic_fast",
        norm_affine: bool = False,
        tie_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__()
        out_dim = num_classes if num_classes is not None else vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            Block(
                d_model=d_model,
                n_heads=n_heads,
                ff_dim=ff_dim,
                attn_type=attn_type,
                norm_affine=norm_affine,
                **kwargs,
            )
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model, affine=norm_affine)
        self.head = nn.Linear(d_model, out_dim, bias=False)
        if tie_embeddings and out_dim == vocab_size:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def qk_parameters(self) -> int:
        return sum(b.attn.qk_parameters() for b in self.blocks)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm_f(x))
        if targets is None:
            return logits
        if targets.dim() == 1:
            loss = F.cross_entropy(logits[:, -1, :], targets)
        else:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        return logits, loss


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randint(0, 128, (4, 64))
    for mode in ["pair", "cyclic", "cyclic_fast"]:
        model = Transformer(vocab_size=128, d_model=256, n_heads=8, n_layers=2, attn_type=mode)
        logits = model(x)
        logits.pow(2).mean().backward()
        print(
            f"{mode:12s} | total params: {model.total_parameters():8d} "
            f"| QK params: {model.qk_parameters():7d} | out: {tuple(logits.shape)}"
        )
