"""
nanoGPT (Karpathy, https://github.com/karpathy/nanoGPT, MIT license) with
ATTENTION-ONLY modifications for the Cyclic-Ring study.

Upstream code is kept verbatim except where marked  # -- [CYCLIC EDIT].

Three attention wirings, selectable via GPTConfig.attn_type:
  pair       : stock nanoGPT CausalSelfAttention (c_attn: D -> 3D; Q,K,V independent)
  cyclic     : one shared QK matrix c_qk: D -> D;  K_h = Q_{(h+1) mod H} (head roll)
               (QK params per block: 2*D^2 -> 1*D^2, -50%; V/O and everything else unchanged)
  fastcyclic : cyclic + FastCycle gate (Section V-B): ring log-ratio dispersion with
               envelope latch + straight-through anchor extrapolation W_eff =
               W0 + gamma*(W-W0). 0 extra learnable params. Measurement-only role split:
               at gamma == 1 it is exactly cyclic. Gate norms are all-reduced across
               DDP ranks so the gate stays identical on every rank.
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

# -- [CYCLIC EDIT] anchor straight-through extrapolation (from the audited reference impl)
class _AnchorExtrapolate(torch.autograd.Function):
    """W_eff = W0 + gamma * (W - W0); straight-through backward (grad passes at 1x)."""

    @staticmethod
    def forward(ctx, w, w0, gamma):
        return w0 + gamma * (w - w0)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None, None


# -- [CYCLIC EDIT] measurement-only role split (from the audited reference impl)
class _FastRoleSplit(torch.autograd.Function):
    """Records per-head query/key role gradient norms on the owning module for the
    gate, then passes gq + gk through unmodified: at gamma == 1 this is exactly cyclic."""

    @staticmethod
    def forward(ctx, z, attn):
        ctx.attn = attn
        return z.clone(), z.clone()

    @staticmethod
    def backward(ctx, gq, gk):
        attn = ctx.attn
        dist_ok = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        # -- [CYCLIC EDIT] audit M9: the all_reduce below is a COLLECTIVE -- every rank
        #    must enter it the same number of times or NCCL hangs. The has-data flag is
        #    all-reduced FIRST so all ranks take the identical branch; ranks without a
        #    prior training-mode forward contribute zero norms (masked out of the mean).
        has = torch.tensor([1.0 if attn._last_x is not None else 0.0],
                           device=gq.device if torch.is_tensor(gq) else "cpu")
        if dist_ok:
            dist.all_reduce(has, op=dist.ReduceOp.SUM)
        if has.item() == 0.0:
            return gq + gk, None  # no rank measured anything (e.g. autograd.grad probes)
        with torch.no_grad():
            H, Dh = attn.n_head, attn.hs
            if attn._last_x is not None:
                x32 = attn._last_x.float()
                GQ = gq.detach().float().reshape(-1, H * Dh).t() @ x32.reshape(-1, attn.n_embd)
                GK = gk.detach().float().reshape(-1, H * Dh).t() @ x32.reshape(-1, attn.n_embd)
                n_q = GQ.reshape(H, Dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
                n_k = GK.reshape(H, Dh, -1).flatten(1).norm(dim=1).clamp_min(1e-12)
            else:
                n_q = torch.zeros(H, device=gq.device)
                n_k = torch.zeros(H, device=gq.device)
            if dist_ok:
                # -- [CYCLIC EDIT] DDP: all-reduce gate norms so every rank computes
                #    the identical gamma (without this, ranks diverge in W_eff).
                mine = torch.tensor([1.0 if attn._last_x is not None else 0.0], device=gq.device)
                n_q = n_q * mine
                n_k = n_k * mine
                dist.all_reduce(n_q, op=dist.ReduceOp.SUM)
                dist.all_reduce(n_k, op=dist.ReduceOp.SUM)
                cnt = torch.tensor([1.0 if attn._last_x is not None else 0.0], device=gq.device)
                dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
                n_q = n_q / cnt.clamp_min(1.0)
                n_k = n_k / cnt.clamp_min(1.0)
            attn._update_gate(n_q, n_k)
        return gq + gk, None


# -- [CYCLIC EDIT] cyclic ring attention: K_h = Q_{(h+1) mod H}, one shared QK matrix
class CyclicSelfAttention(nn.Module):
    """Cyclic ring wiring. QK params: c_qk is D -> D (1*D^2) vs pair's 2*D^2.
    Position handling is untouched (wpe) -- only the head-dim roll defines K."""

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0 and config.n_head >= 2
        self.c_qk = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)  # shared Q/K matrix
        self.c_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.hs = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        q = self.c_qk(x).view(B, T, self.n_head, self.hs).transpose(1, 2)   # (B, nh, T, hs)
        k = torch.roll(q, shifts=-1, dims=1)                                # K_h = Q_{h+1 mod H}
        v = self.c_v(x).view(B, T, self.n_head, self.hs).transpose(1, 2)
        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None,
                                                                 dropout_p=self.dropout if self.training else 0,
                                                                 is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


# -- [CYCLIC EDIT] FastCycle gate: identical constants to the audited reference impl
class FastCyclicSelfAttention(CyclicSelfAttention):

    kind = "fastcyclic"

    def __init__(self, config, gamma_max=1.55, sigma=0.35, warmup_start=5, warmup_len=15,
                 beta_up=0.90, beta_down=0.985, latch=True):
        super().__init__(config)
        self.gamma_max, self.sigma = gamma_max, sigma
        self.warmup_start, self.warmup_len = warmup_start, warmup_len
        self.beta_up, self.beta_down, self.latch = beta_up, beta_down, latch
        # persistent: the anchor must survive save/load or resume shifts the pivot
        self.register_buffer("w0", torch.empty_like(self.c_qk.weight), persistent=True)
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
        """Restore gate state on resume so a duty-cycle boundary does not reset gamma."""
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
        W <- W0 + gamma*(W - W0). After this the layer's plain forward (gamma=1
        semantics) computes exactly what training computed via w_eff. Returns True
        if a fold happened. Call ONCE at final-save time; not for mid-run ckpts."""
        if not self._w0_synced or abs(self.gamma_bar - 1.0) <= 1e-6:
            return False
        g = float(self.gamma_bar)
        self.c_qk.weight.copy_(self.w0 + g * (self.c_qk.weight - self.w0))
        self.gamma_bar = 1.0
        self._w0_synced = False  # pivot consumed; post-fold W is the trained W_eff
        return True

    @torch.no_grad()
    def _update_gate(self, n_q, n_k):
        # audit M3: optimizer-step units (see core.py note); trainer sets micro_per_step
        self.step_count += 1.0 / float(getattr(self, "micro_per_step", 1.0))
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
        B, T, C = x.size()
        if self.training and not self._w0_synced:
            with torch.no_grad():
                self.w0.copy_(self.c_qk.weight.detach())
                self._w0_synced = True
        # train AND eval must compute the same function: w_eff in both modes
        if abs(self.gamma_bar - 1.0) > 1e-6:
            w_eff = _AnchorExtrapolate.apply(self.c_qk.weight, self.w0, self.gamma_bar)
        else:
            w_eff = self.c_qk.weight
        z = F.linear(x, w_eff, self.c_qk.bias)
        if self.training and torch.is_grad_enabled():
            self._last_x = x.detach()
            zq, zk = _FastRoleSplit.apply(z, self)
        else:
            zq, zk = z, z
        q = zq.view(B, T, self.n_head, self.hs).transpose(1, 2)
        k = torch.roll(zk.view(B, T, self.n_head, self.hs).transpose(1, 2), shifts=-1, dims=1)
        v = self.c_v(x).view(B, T, self.n_head, self.hs).transpose(1, 2)
        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None,
                                                                 dropout_p=self.dropout if self.training else 0,
                                                                 is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        # -- [CYCLIC EDIT] attention class chosen by config.attn_type; nothing else changes
        attn_cls = {"pair": CausalSelfAttention,
                    "cyclic": CyclicSelfAttention,
                    "fastcyclic": FastCyclicSelfAttention}[getattr(config, "attn_type", "pair")]
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = attn_cls(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    attn_type: str = "pair"  # -- [CYCLIC EDIT]

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def qk_param_count(self):
        """ -- [CYCLIC EDIT] QK-only parameter count for the -50% claim. """
        total = 0
        for block in self.transformer.h:
            attn = block.attn
            if hasattr(attn, 'c_attn'):        # pair: Q and K slices of the fused projection
                D = attn.n_embd
                total += attn.c_attn.weight[:2 * D, :].numel()
            else:                              # cyclic / fastcyclic: the shared matrix
                total += attn.c_qk.weight.numel()
        return total

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt, peak_tflops=76.7):
        """ estimate model flops utilization (MFU) in units of the GPU's peak FLOPS for
        the accumulator dtype actually used: bf16 autocast accumulates in fp32
        (RTX A4000 = 76.7, A100 = 156 TFLOPS; the fp16-accumulate figures, 153/312,
        are 2x higher and NOT what these runs achieve) """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = peak_tflops * 1e12
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
