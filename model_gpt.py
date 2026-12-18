import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from attention import FastCyclicAttention, make_attention


class LayerNorm(nn.Module):
  def __init__(self, d_model, bias=True):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(d_model))
    self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None

  def forward(self, inputs):
    return F.layer_norm(
      inputs, self.weight.shape, self.weight, self.bias, 1e-5
    )


@dataclass
class GPTConfig:
  vocab_size: int = 50257
  max_sequence: int = 1024
  d_model: int = 1024
  n_layers: int = 24
  n_heads: int = 16
  d_ff: int = 4096
  dropout: float = 0.0
  bias: bool = True
  attention_type: str = "pair"
  use_rope: bool = False


class GPTMLP(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.up = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
    self.down = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
    self.dropout = nn.Dropout(config.dropout)

  def forward(self, inputs):
    return self.dropout(self.down(F.gelu(self.up(inputs))))


class GPTBlock(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.attention_norm = LayerNorm(config.d_model, bias=config.bias)
    self.attention = make_attention(
      config.attention_type,
      config.d_model,
      config.n_heads,
      dropout=config.dropout,
      causal=True,
      use_rope=config.use_rope,
      bias=config.bias,
    )
    self.feed_forward_norm = LayerNorm(config.d_model, bias=config.bias)
    self.feed_forward = GPTMLP(config)

  def forward(self, inputs):
    inputs = inputs + self.attention(self.attention_norm(inputs))
    inputs = inputs + self.feed_forward(self.feed_forward_norm(inputs))
    return inputs


class GPT(nn.Module):
  def __init__(self, config):
    super().__init__()
    if config.d_model % config.n_heads != 0:
      raise ValueError("d_model must be divisible by n_heads")
    self.config = config
    self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
    self.position_embedding = nn.Embedding(config.max_sequence, config.d_model)
    self.embedding_dropout = nn.Dropout(config.dropout)
    self.blocks = nn.ModuleList([GPTBlock(config) for _ in range(config.n_layers)])
    self.final_norm = LayerNorm(config.d_model, bias=config.bias)
    self.output = nn.Linear(config.d_model, config.vocab_size, bias=False)
    self.apply(self.initialize)
    residual_std = 0.02 / math.sqrt(2 * config.n_layers)
    for block in self.blocks:
      nn.init.normal_(block.attention.output.weight, std=residual_std)
      nn.init.normal_(block.feed_forward.down.weight, std=residual_std)
      if isinstance(block.attention, FastCyclicAttention):
        block.attention.reset_anchor()
    self.output.weight = self.token_embedding.weight

  def initialize(self, module):
    if isinstance(module, nn.Linear):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)
      if module.bias is not None:
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
      nn.init.normal_(module.weight, mean=0.0, std=0.02)

  def qk_parameter_count(self):
    return sum(block.attention.qk_parameter_count() for block in self.blocks)

  def num_parameters(self):
    return sum(parameter.numel() for parameter in self.parameters())

  def forward(self, tokens, targets=None):
    _, sequence = tokens.shape
    if sequence > self.config.max_sequence:
      raise ValueError("sequence is longer than max_sequence")
    positions = torch.arange(sequence, device=tokens.device)
    hidden = self.token_embedding(tokens) + self.position_embedding(positions)[None]
    hidden = self.embedding_dropout(hidden)
    for block in self.blocks:
      hidden = block(hidden)
    hidden = self.final_norm(hidden)
    logits = self.output(hidden)
    loss = None
    if targets is not None:
      loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-100,
      )
    return logits, loss

  def update_fast_cycle(self):
    for block in self.blocks:
      if isinstance(block.attention, FastCyclicAttention):
        block.attention.update_gate()

  def fast_cycle_state(self):
    return [
      block.attention.gate_state()
      for block in self.blocks
      if isinstance(block.attention, FastCyclicAttention)
    ]

  def config_dict(self):
    return asdict(self.config)


def gpt_355m(
  attention_type,
  vocab_size=50257,
  max_sequence=1024,
  bias=True,
  dropout=0.0,
):
  return GPT(
    GPTConfig(
      vocab_size=vocab_size,
      max_sequence=max_sequence,
      d_model=1024,
      n_layers=24,
      n_heads=16,
      d_ff=4096,
      dropout=dropout,
      bias=bias,
      attention_type=attention_type,
    )
  )
