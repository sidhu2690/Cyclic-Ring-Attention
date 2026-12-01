import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RotaryEmbedding(nn.Module):
  def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
    super().__init__()
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self._build_cache(max_seq_len)

  def _build_cache(self, seq_len: int):
    t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
    freqs = torch.outer(t, self.inv_freq)
    self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
    self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, Dh)
    T = x.size(2)
    if T > self.cos.size(2):
      self._build_cache(T)
    cos = self.cos[:, :, :T, :].to(x.dtype)
    sin = self.sin[:, :, :T, :].to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class PairAttention(nn.Module):
  """Standard multi-head self-attention with separate W_q and W_k (2 * D^2 QK params)."""

  def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 4096, causal: bool = True):
    super().__init__()
    assert d_model % n_heads == 0
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.causal = causal

    self.w_q = nn.Linear(d_model, d_model, bias=False)
    self.w_k = nn.Linear(d_model, d_model, bias=False)
    self.w_v = nn.Linear(d_model, d_model, bias=False)
    self.w_o = nn.Linear(d_model, d_model, bias=False)
    self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

  def qk_parameters(self) -> int:
    return self.w_q.weight.numel() + self.w_k.weight.numel()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    H, Dh = self.n_heads, self.head_dim

    q = self.w_q(x).view(B, T, H, Dh).transpose(1, 2)
    k = self.w_k(x).view(B, T, H, Dh).transpose(1, 2)
    v = self.w_v(x).view(B, T, H, Dh).transpose(1, 2)

    q = self.rope(q)
    k = self.rope(k)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
    out = out.transpose(1, 2).contiguous().view(B, T, D)
    return self.w_o(out)


class CyclicAttention(nn.Module):
  """
  Plain Cyclic Ring Attention (1 * D^2 QK params, 50% QK reduction).
  Head h uses W_h for queries and W_{(h+1) mod H} for keys.
  """

  def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 4096, causal: bool = True):
    super().__init__()
    assert d_model % n_heads == 0 and n_heads >= 2
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.causal = causal

    self.w_qk = nn.Linear(d_model, d_model, bias=False)
    self.w_v = nn.Linear(d_model, d_model, bias=False)
    self.w_o = nn.Linear(d_model, d_model, bias=False)
    self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

  def qk_parameters(self) -> int:
    return self.w_qk.weight.numel()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    H, Dh = self.n_heads, self.head_dim

    z = self.w_qk(x).view(B, T, H, Dh).transpose(1, 2)
    v = self.w_v(x).view(B, T, H, Dh).transpose(1, 2)

    q = self.rope(z)
    k = torch.roll(q, shifts=-1, dims=1)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
    out = out.transpose(1, 2).contiguous().view(B, T, D)
    return self.w_o(out)


class _AnchorExtrapolate(torch.autograd.Function):
  @staticmethod
  def forward(ctx, w: torch.Tensor, w0: torch.Tensor, gamma: float) -> torch.Tensor:
    return w0 + gamma * (w - w0)

  @staticmethod
  def backward(ctx, grad_out: torch.Tensor):
    return grad_out, None, None


class _RoleSplit(torch.autograd.Function):
  @staticmethod
  def forward(ctx, z: torch.Tensor, x: torch.Tensor, attn: "FastCyclicAttention"):
    ctx.attn = attn
    if attn.sensor_space == "weight":
      ctx.save_for_backward(x.detach())
    return z, z

  @staticmethod
  def backward(ctx, gq: torch.Tensor, gk: torch.Tensor):
    attn = ctx.attn
    with torch.no_grad():
      H, Dh = attn.n_heads, attn.head_dim
      if attn.sensor_space == "weight":
        (x_det,) = ctx.saved_tensors
        u = x_det.reshape(-1, x_det.size(-1))
        gq_2d = gq.detach().reshape(-1, H * Dh)
        gk_2d = gk.detach().reshape(-1, H * Dh)
        GQ = torch.matmul(gq_2d.t(), u).view(H, Dh, -1)
        GK = torch.matmul(gk_2d.t(), u).view(H, Dh, -1)
        n_q = GQ.flatten(1).norm(dim=1).clamp_min(1e-12)
        n_k = GK.flatten(1).norm(dim=1).clamp_min(1e-12)
      else:
        n_q = gq.detach().reshape(-1, H, Dh).norm(dim=(0, 2)).clamp_min(1e-12)
        n_k = gk.detach().reshape(-1, H, Dh).norm(dim=(0, 2)).clamp_min(1e-12)
      attn._update_gate(n_q, n_k)
    return gq + gk, None, None


class FastCyclicAttention(nn.Module):
  """
  Fast Cyclic Ring Attention (1 * D^2 QK params, 0 extra learnable params).
  Uses ring log-ratio dispersion (delta_ring) with an envelope latch and
  straight-through anchor extrapolation to escape the symmetric ring saddle.
  """

  def __init__(
    self,
    d_model: int,
    n_heads: int,
    max_seq_len: int = 4096,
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
    assert d_model % n_heads == 0 and n_heads >= 2
    self.d_model = d_model
    self.n_heads = n_heads
    self.head_dim = d_model // n_heads
    self.causal = causal

    self.gamma_max = gamma_max
    self.sigma = sigma
    self.warmup_start = warmup_start
    self.warmup_len = warmup_len
    self.beta_up = beta_up
    self.beta_down = beta_down
    self.latch = latch
    self.sensor_space = sensor_space

    self.w_qk = nn.Linear(d_model, d_model, bias=False)
    self.w_v = nn.Linear(d_model, d_model, bias=False)
    self.w_o = nn.Linear(d_model, d_model, bias=False)
    self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)

    self.register_buffer("w0", torch.empty_like(self.w_qk.weight), persistent=False)
    self.reset_gate()

  def reset_gate(self):
    self._w0_synced = False
    self.gamma_bar = 1.0
    self.delta_bar = 0.0
    self.delta_env = 0.0
    self.step_count = 0

  def qk_parameters(self) -> int:
    return self.w_qk.weight.numel()

  @torch.no_grad()
  def _update_gate(self, n_q: torch.Tensor, n_k: torch.Tensor):
    self.step_count += 1
    r = n_k / n_q
    delta = float(torch.sqrt(torch.mean(torch.log(r) ** 2)).item())

    if self.step_count == 1:
      self.delta_bar = delta
    else:
      self.delta_bar = 0.8 * self.delta_bar + 0.2 * delta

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
    H, Dh = self.n_heads, self.head_dim

    if self.training and not self._w0_synced:
      with torch.no_grad():
        self.w0.copy_(self.w_qk.weight.detach())
        self._w0_synced = True

    if self.training and abs(self.gamma_bar - 1.0) > 1e-6:
      w_eff = _AnchorExtrapolate.apply(self.w_qk.weight, self.w0, self.gamma_bar)
    else:
      w_eff = self.w_qk.weight

    z = F.linear(x, w_eff)
    if self.training and torch.is_grad_enabled():
      zq, zk = _RoleSplit.apply(z, x, self)
    else:
      zq, zk = z, z

    q = zq.view(B, T, H, Dh).transpose(1, 2)
    k = zk.view(B, T, H, Dh).transpose(1, 2)
    v = self.w_v(x).view(B, T, H, Dh).transpose(1, 2)

    q = self.rope(q)
    k = torch.roll(self.rope(k), shifts=-1, dims=1)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
    out = out.transpose(1, 2).contiguous().view(B, T, D)
    return self.w_o(out)


class Block(nn.Module):
  def __init__(self, d_model: int, n_heads: int, ff_dim: int, attn_type: str = "cyclic_fast", **kwargs):
    super().__init__()
    self.attn_norm = nn.LayerNorm(d_model)
    if attn_type == "pair":
      self.attn = PairAttention(d_model, n_heads, **kwargs)
    elif attn_type == "cyclic":
      self.attn = CyclicAttention(d_model, n_heads, **kwargs)
    elif attn_type == "cyclic_fast":
      self.attn = FastCyclicAttention(d_model, n_heads, **kwargs)
    else:
      raise ValueError(f"Unknown attn_type: {attn_type}")

    self.ff_norm = nn.LayerNorm(d_model)
    self.ff = nn.Sequential(
      nn.Linear(d_model, ff_dim),
      nn.GELU(),
      nn.Linear(ff_dim, d_model),
    )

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
    num_classes: int = None,
    attn_type: str = "cyclic_fast",
    **kwargs,
  ):
    super().__init__()
    self.tok_emb = nn.Embedding(vocab_size, d_model)
    self.blocks = nn.ModuleList([
      Block(d_model, n_heads, ff_dim, attn_type=attn_type, **kwargs)
      for _ in range(n_layers)
    ])
    self.norm_f = nn.LayerNorm(d_model)
    self.head = nn.Linear(d_model, num_classes or vocab_size, bias=False)
    self.apply(self._init_weights)

  def _init_weights(self, m: nn.Module):
    if isinstance(m, (nn.Linear, nn.Embedding)):
      nn.init.normal_(m.weight, mean=0.0, std=0.02)
      if hasattr(m, "bias") and m.bias is not None:
        nn.init.zeros_(m.bias)

  def qk_parameters(self) -> int:
    return sum(b.attn.qk_parameters() for b in self.blocks)

  def forward(self, idx: torch.Tensor) -> torch.Tensor:
    x = self.tok_emb(idx)
    for blk in self.blocks:
      x = blk(x)
    return self.head(self.norm_f(x))


if __name__ == "__main__":
  x = torch.randint(0, 128, (4, 64))
  for mode in ["pair", "cyclic", "cyclic_fast"]:
    model = Transformer(vocab_size=128, d_model=256, n_heads=8, n_layers=2, attn_type=mode)
    logits = model(x)
    logits.pow(2).mean().backward()
    print(f"{mode:12s} | QK params: {model.qk_parameters():7d} | out: {tuple(logits.shape)}")
