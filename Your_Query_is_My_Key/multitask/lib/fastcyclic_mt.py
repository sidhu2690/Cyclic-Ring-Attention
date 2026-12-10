"""FastCyclicAttention for the multitask stack (fused6/plain_cyclic conventions).

Same forward as PlainCyclicSelfAttention (fused6 rope, roll -1 over heads) with the
turn-27 envelope-latch gate. 0 extra learnable parameters; identical to plain
cyclic when gamma_bar == 1 (verified in common/core.py tests for the twin port).

Role-grad norms are measured at z (pre-rope): the RoPE Jacobian is orthogonal and
acts per position within each head, so ||G_role|| per head is identical measured
pre- or post-rope (same argument as the common-core port).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fused6 import apply_rope_single


class _AnchorExtrapolate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, w0, gamma: float):
        return w0 + gamma * (w - w0)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None, None


class _RoleSplitMT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, attn):
        ctx.attn = attn
        return z.clone(), z.clone()

    @staticmethod
    def backward(ctx, gq, gk):
        attn = ctx.attn
        with torch.no_grad():
            if attn._last_x is None:
                # backward without a prior training-mode forward: nothing to measure
                return gq + gk, None
            H, Dh = attn.n_heads, attn.d_head
            x = attn._last_x
            x32 = x.float()
            GQ = gq.detach().float().reshape(-1, H * Dh).t() @ x32.reshape(-1, attn.d_model)
            GK = gk.detach().float().reshape(-1, H * Dh).t() @ x32.reshape(-1, attn.d_model)
            n_q = GQ.reshape(H, Dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
            n_k = GK.reshape(H, Dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
            attn._update_gate(n_q, n_k)
        return gq + gk, None


class FastCyclicSelfAttentionMT(nn.Module):
    def __init__(self, d_model, n_heads, max_len=2048, rope_base=10000.0,
                 gamma_max=1.55, sigma=0.35, warmup_start=5, warmup_len=15,
                 beta_up=0.90, beta_down=0.985, latch=True):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        self.gamma_max, self.sigma = gamma_max, sigma
        self.warmup_start, self.warmup_len = warmup_start, warmup_len
        self.beta_up, self.beta_down, self.latch = beta_up, beta_down, latch
        self.w_qk = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.w_qk.weight, mean=0., std=.02)
        nn.init.normal_(self.w_v.weight, mean=0., std=.02)
        nn.init.normal_(self.w_o.weight, mean=0., std=.02)
        inv_freq = rope_base ** (-2. * torch.arange(self.d_head // 2, dtype=torch.float32) / self.d_head)
        freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)
        self.register_buffer('cos_cached', freqs.cos().view(1, max_len, 1, self.d_head // 2), persistent=False)
        self.register_buffer('sin_cached', freqs.sin().view(1, max_len, 1, self.d_head // 2), persistent=False)
        # persistent: the anchor must survive save/load or resume shifts the pivot
        self.register_buffer('w0', torch.empty_like(self.w_qk.weight), persistent=True)
        self.reset_gate()

    def reset_gate(self):
        self._w0_synced = False
        self.gamma_bar = 1.0
        self.delta_bar = 0.0
        self.delta_env = 0.0
        self.step_count = 0
        self._last_x = None

    def gate_state(self):
        """Serialisable mutable gate state (call before saving checkpoints)."""
        return {"gamma_bar": self.gamma_bar, "delta_bar": self.delta_bar,
                "delta_env": self.delta_env, "step_count": self.step_count,
                "w0_synced": self._w0_synced, "w0": self.w0.detach().clone()}

    def load_gate_state(self, st):
        """Restore gate state so a resume does not reset gamma to plain cyclic."""
        self.gamma_bar = float(st["gamma_bar"])
        self.delta_bar = float(st["delta_bar"])
        self.delta_env = float(st["delta_env"])
        self.step_count = int(st["step_count"])
        self._w0_synced = bool(st["w0_synced"])
        with torch.no_grad():
            self.w0.copy_(st["w0"].to(self.w0.device))

    @torch.no_grad()
    def fold_weights(self):
        """Materialise the trained function into the raw weights:
        W <- W0 + gamma*(W - W0). Call ONCE at final-save time."""
        if not self._w0_synced or abs(self.gamma_bar - 1.0) <= 1e-6:
            return False
        g = float(self.gamma_bar)
        self.w_qk.weight.copy_(self.w0 + g * (self.w_qk.weight - self.w0))
        self.gamma_bar = 1.0
        self._w0_synced = False
        return True

    def qk_parameters(self):
        return self.w_qk.weight.numel()

    @torch.no_grad()
    def _update_gate(self, n_q, n_k):
        # audit M3: optimizer-step units; trainer sets module.micro_per_step = grad_accum
        self.step_count += 1.0 / float(getattr(self, "micro_per_step", 1.0))
        r = n_k / n_q
        delta = float(torch.sqrt(torch.mean(torch.log(r) ** 2)).item())
        self.delta_bar = delta if self.step_count == 1 else 0.8 * self.delta_bar + 0.2 * delta
        if self.latch and self.step_count >= (self.warmup_start + self.warmup_len):
            self.delta_env = max(self.delta_env, self.delta_bar)
            s = self.delta_env
        else:
            s = self.delta_bar
        w_t = max(0.0, min(1.0, (self.step_count - self.warmup_start) / float(self.warmup_len)))
        g_val = math.exp(-min((s * s) / (2.0 * self.sigma * self.sigma), 80.0))
        gamma_raw = 1.0 + w_t * (self.gamma_max - 1.0) * g_val
        beta = self.beta_up if gamma_raw >= self.gamma_bar else self.beta_down
        self.gamma_bar = beta * self.gamma_bar + (1.0 - beta) * gamma_raw

    def forward(self, x, is_causal=True):
        B, T, D = x.shape
        H, dh = self.n_heads, self.d_head
        if self.training and not self._w0_synced:
            with torch.no_grad():
                self.w0.copy_(self.w_qk.weight.detach())
                self._w0_synced = True
        # train AND eval must compute the same function: w_eff in both modes
        if abs(self.gamma_bar - 1.0) > 1e-6:
            w_eff = _AnchorExtrapolate.apply(self.w_qk.weight, self.w0, self.gamma_bar)
        else:
            w_eff = self.w_qk.weight
        z = F.linear(x, w_eff)
        if self.training and torch.is_grad_enabled():
            self._last_x = x.detach()
            zq, zk = _RoleSplitMT.apply(z, self)
        else:
            zq, zk = z, z
        cos = self.cos_cached[:, :T].to(x.dtype)
        sin = self.sin_cached[:, :T].to(x.dtype)
        q = apply_rope_single(zq.view(B, T, H, dh), cos, sin)
        k = torch.roll(apply_rope_single(zk.view(B, T, H, dh), cos, sin), shifts=-1, dims=2)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = self.w_v(x).view(B, T, H, dh).permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.permute(0, 2, 1, 3).reshape(B, T, D)
        return self.w_o(out)
