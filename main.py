import math
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.distributed as dist

class SplitHalfRoPE(nn.Module):
  def __init__(self, head_dim: int, theta: float = 10000.0):
    super().__init__()
    assert head_dim % 2 == 0, "head_dim must be even for SplitHalfRoPE"
    self.head_dim, self.theta = head_dim, theta
    self.register_buffer("cos_cached", None, persistent=False)
    self.register_buffer("sin_cached", None, persistent=False)

  def _build(self, n: int, device, dtype):
    inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2, device=device).float() / self.head_dim))
    t = torch.arange(n, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                    # (n, dh/2)
    emb = torch.cat((freqs, freqs), dim=-1)             # (n, dh)
    self.cos_cached = emb.cos()[None, None, :, :]
    self.sin_cached = emb.sin()[None, None, :, :]

  @staticmethod
  def _rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)

  def forward(self, x):                                 # x: (B, H, T, dh)
    T = x.size(-2)
    if (self.cos_cached is None or T > self.cos_cached.size(-2) or self.cos_cached.device != x.device):
      self._build(max(T, 2048), x.device, x.dtype)
    cos = self.cos_cached[:, :, :T, :].to(x.dtype)
    sin = self.sin_cached[:, :, :T, :].to(x.dtype)
    return x * cos + self._rotate_half(x) * sin




class PairAttention(nn.Module):
  #Standard multi head attention, independent Q and K (2*D^2 QK params.)

  kind = "pair"

  def __init__(self, d_model: int, n_heads: int, head_dim: int, bias: bool = False, rope: SplitHalfRoPE | None = None):
    super().__init__()
    assert n_heads * head_dim == d_model
    self.H, self.dh, self.d_model = n_heads, head_dim, d_model
    self.wq = nn.Linear(d_model, d_model, bias=bias)
    self.wk = nn.Linear(d_model, d_model, bias=bias)
    self.wv = nn.Linear(d_model, d_model, bias=bias)
    self.wo = nn.Linear(d_model, d_model, bias=bias)
    self.rope = rope

  def qk_parameters(self) -> int:
    return self.wq.weight.numel() + self.wk.weight.numel()

  def forward(self, x):                                 # x: (B, T, D)
    B, T, D = x.shape
    q = self.wq(x).view(B, T, self.H, self.dh).transpose(1, 2)
    k = self.wk(x).view(B, T, self.H, self.dh).transpose(1, 2)
    v = self.wv(x).view(B, T, self.H, self.dh).transpose(1, 2)
    if self.rope is not None:
      q, k = self.rope(q), self.rope(k)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


class CyclicAttention(nn.Module):
  """One shared QK projection instead of two -> 1*D^2 QK params (-50%)"""

  kind = "cyclic"

  def __init__(self, d_model: int, n_heads: int, head_dim: int, bias: bool = False, rope: SplitHalfRoPE | None = None):
    super().__init__()
    assert n_heads * head_dim == d_model and n_heads >= 2
    self.H, self.dh, self.d_model = n_heads, head_dim, d_model
    self.w_qk = nn.Linear(d_model, d_model, bias=bias)   # shared Q/K matrix
    self.wv = nn.Linear(d_model, d_model, bias=bias)
    self.wo = nn.Linear(d_model, d_model, bias=bias)
    self.rope = rope

  def qk_parameters(self) -> int:
    return self.w_qk.weight.numel()

  def head_queries(self, x):                              # (B, T, D) -> (B, H, T, dh)
    B, T, _ = x.shape
    z = self.w_qk(x).view(B, T, self.H, self.dh).transpose(1, 2)
    return self.rope(z) if self.rope is not None else z

  @staticmethod
  def keys_from_queries(z):
    return torch.roll(z, shifts=-1, dims=1)             # dims=1 is the HEAD dim

  def forward(self, x):
    B, T, D = x.shape
    q = self.head_queries(x)
    k = self.keys_from_queries(q)
    v = self.wv(x).view(B, T, self.H, self.dh).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))




class _AnchorExtrapolate(torch.autograd.Function):
  """W_eff = W0 + gamma * (W - W0); straight-through backward (grad passes at 1x)."""

  @staticmethod
  def forward(ctx, w, w0, gamma):
    return w0 + gamma * (w - w0)

  @staticmethod
  def backward(ctx, grad_out):
    return grad_out, None, None


class _RoleSplit(torch.autograd.Function):
  """Measurement-only: forward is the identity split (zq = zk = z); backward
  measures per-head ||dL/dQ|| vs ||dL/dK|| for the gate, then passes gq + gk
  through untouched. At gamma == 1 the layer is exactly plain cyclic."""

  @staticmethod
  def forward(ctx, z, attn):
    ctx.attn = attn
    return z.clone(), z.clone()

  @staticmethod
  def backward(ctx, gq, gk):
    attn = ctx.attn
    dist_ok = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    has = torch.tensor([1.0 if attn._last_x is not None else 0.0], device=gq.device)
    if dist_ok:
      dist.all_reduce(has, op=dist.ReduceOp.SUM)
    if has.item() == 0.0:
      return gq + gk, None     # no rank measured anything (e.g. probe calls)
    with torch.no_grad():
      H, dh = attn.H, attn.dh
      if attn._last_x is not None:
        x32 = attn._last_x.float()
        GQ = gq.detach().float().reshape(-1, H * dh).t() @ x32.reshape(-1, attn.d_model)
        GK = gk.detach().float().reshape(-1, H * dh).t() @ x32.reshape(-1, attn.d_model)
        n_q = GQ.reshape(H, dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
        n_k = GK.reshape(H, dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
      else:
        n_q = torch.zeros(H, device=gq.device)
        n_k = torch.zeros(H, device=gq.device)
      if dist_ok:
        mine = torch.tensor([1.0 if attn._last_x is not None else 0.0], device=gq.device)
        n_q, n_k = n_q * mine, n_k * mine
        dist.all_reduce(n_q, op=dist.ReduceOp.SUM)
        dist.all_reduce(n_k, op=dist.ReduceOp.SUM)
        cnt = torch.tensor([1.0 if attn._last_x is not None else 0.0], device=gq.device)
        dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
        n_q, n_k = n_q / cnt.clamp_min(1.0), n_k / cnt.clamp_min(1.0)
      attn._update_gate(n_q, n_k)
    return gq + gk, None


class FastCyclicAttention(CyclicAttention):
  """Cyclic + saddle-escape gate (zero extra learnable parameters).

  delta_ring : RMS over heads of ln( ||G^K_h|| / ||G^Q_h|| )   (role asymmetry)
  delta_bar  : EMA(delta_ring),        up 0.8 / down 0.2 per update
  delta_env  : running max of delta_bar, armed after warmup (the "latch")
  gamma_raw  : 1 + w(t) * (gamma_max - 1) * exp(-s^2 / 2 sigma^2)
        with s = delta_env after warmup else delta_bar, and
        w(t) = clamp((t - warmup_start) / warmup_len, 0, 1)
  gamma_bar  : asymmetric EMA of gamma_raw,   up 0.90 / down 0.985
  W_eff      : W0 + gamma_bar * (W - W0)      (anchor extrapolation)

  step_count runs in OPTIMIZER steps: the trainer sets attn.micro_per_step =
  grad_accum (one backward happens per micro-batch). w0 syncs on the first
  training forward and is a PERSISTENT buffer, so resume keeps the pivot.
  """

  kind = "fastcyclic"

  def __init__(self, d_model: int, n_heads: int, head_dim: int,
        bias: bool = False, rope: SplitHalfRoPE | None = None,
        gamma_max: float = 1.55, sigma: float = 0.35,
        warmup_start: int = 5, warmup_len: int = 15,
        beta_up: float = 0.90, beta_down: float = 0.985, latch: bool = True):
    super().__init__(d_model, n_heads, head_dim, bias=bias, rope=rope)
    self.gamma_max, self.sigma = gamma_max, sigma
    self.warmup_start, self.warmup_len = warmup_start, warmup_len
    self.beta_up, self.beta_down, self.latch = beta_up, beta_down, latch
    self.micro_per_step = 1.0
    self.register_buffer("w0", torch.empty_like(self.w_qk.weight), persistent=True)
    self.reset_gate()

  def reset_gate(self):
    self._w0_synced = False
    self.gamma_bar = 1.0
    self.delta_bar = 0.0
    self.delta_env = 0.0
    self.step_count = 0
    self._last_x = None

  def gate_state(self):
    """Serializable mutable state -- call before saving a checkpoint."""
    return {"gamma_bar": self.gamma_bar, "delta_bar": self.delta_bar,
        "delta_env": self.delta_env, "step_count": self.step_count,
        "w0_synced": self._w0_synced, "w0": self.w0.detach().clone()}

  def load_gate_state(self, st):
    """Restore after resume so a duty-cycle boundary does not reset gamma."""
    self.gamma_bar = float(st["gamma_bar"])
    self.delta_bar = float(st["delta_bar"])
    self.delta_env = float(st["delta_env"])
    self.step_count = int(st["step_count"])
    self._w0_synced = bool(st["w0_synced"])
    with torch.no_grad():
      self.w0.copy_(st["w0"].to(self.w0.device))

  @torch.no_grad()
  def fold_weights(self) -> bool:
    """W <- W0 + gamma*(W - W0): the saved network IS the trained network.
    Call ONCE at final save. Returns True if a fold happened."""
    if not self._w0_synced or abs(self.gamma_bar - 1.0) <= 1e-6:
      return False
    g = float(self.gamma_bar)
    self.w_qk.weight.copy_(self.w0 + g * (self.w_qk.weight - self.w0))
    self.gamma_bar = 1.0
    self._w0_synced = False      # pivot consumed; post-fold W is the trained W_eff
    return True

  @torch.no_grad()
  def _update_gate(self, n_q, n_k):
    self.step_count += 1.0 / float(self.micro_per_step)      # optimizer steps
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

  def forward(self, x):
    B, T, D = x.shape
    if self.training and not self._w0_synced:                # first train fwd: pin pivot
      with torch.no_grad():
        self.w0.copy_(self.w_qk.weight.detach())
        self._w0_synced = True
    if abs(self.gamma_bar - 1.0) > 1e-6:                     # train AND eval alike
      w_eff = _AnchorExtrapolate.apply(self.w_qk.weight, self.w0, self.gamma_bar)
    else:
      w_eff = self.w_qk.weight
    z = F.linear(x, w_eff, self.w_qk.bias)
    if self.training and torch.is_grad_enabled():
      self._last_x = x.detach()
      zq, zk = _RoleSplit.apply(z, self)
    else:
      zq = zk = z
    q = zq.view(B, T, self.H, self.dh).transpose(1, 2)
    k = self.keys_from_queries(zk.view(B, T, self.H, self.dh).transpose(1, 2))
    if self.rope is not None:
      q, k = self.rope(q), self.rope(k)
    v = self.wv(x).view(B, T, self.H, self.dh).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return self.wo(out.transpose(1, 2).contiguous().view(B, T, D))


def make_attention(kind: str, d_model: int, n_heads: int, head_dim: int,
          bias: bool = False, rope: SplitHalfRoPE | None = None):
  """The only place that maps a name to a class."""
  table = {"pair": PairAttention, "cyclic": CyclicAttention, "fastcyclic": FastCyclicAttention}
  assert kind in table, f"unknown attention kind: {kind}"
  return table[kind](d_model, n_heads, head_dim, bias=bias, rope=rope)
