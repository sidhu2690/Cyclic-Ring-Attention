import torch

from attention import (
  CyclicAttention,
  FastCyclicAttention,
  PairAttention,
  make_attention,
)
from model import TransformerModel
from model_gpt import GPT, GPTConfig


def test_attention_shapes_and_counts():
  inputs = torch.randn(2, 8, 32)
  pair = PairAttention(32, 4)
  cyclic = CyclicAttention(32, 4)
  assert pair(inputs).shape == inputs.shape
  assert cyclic(inputs).shape == inputs.shape
  assert pair.qk_parameter_count() == 2 * 32 * 32
  assert cyclic.qk_parameter_count() == 32 * 32
  assert isinstance(make_attention("normal", 32, 4), PairAttention)


def test_fast_cycle_gate_has_no_learnable_gate_parameters():
  attention = FastCyclicAttention(32, 4)
  inputs = torch.randn(2, 8, 32, requires_grad=True)
  output = attention(inputs)
  output.square().mean().backward()
  attention.update_gate()
  state = attention.gate_state()
  assert state["step"] == 1
  assert 1.0 <= state["gamma"] <= 1.55
  assert sum(parameter.numel() for parameter in attention.parameters()) == (
    32 * 32 + 2 * 32 * 32
  )


def test_fast_cycle_anchor_gate_uses_straight_through_gradient():
  attention = FastCyclicAttention(4, 1)
  attention.gate_gamma.fill_(1.55)
  effective = attention.effective_query_key()
  gradient = torch.autograd.grad(effective.square().sum(), attention.query_key.weight)[0]
  assert torch.allclose(gradient, 2.0 * attention.query_key.weight)



def test_fast_cycle_gate_latches_after_warmup():
  attention = FastCyclicAttention(4, 1)
  for step in range(1, 21):
    attention.tracker.reset()
    attention.tracker.record("query", torch.tensor([1.0]))
    attention.tracker.record("key", torch.tensor([2.0]))
    attention.update_gate()
    if step < attention.warmup_end:
      assert attention.gate_peak.item() == 0.0
  assert attention.gate_peak.item() > 0.0


def test_cyclic_output_is_finite():
  attention = CyclicAttention(32, 4, causal=True)
  inputs = torch.randn(2, 8, 32)
  assert torch.isfinite(attention(inputs)).all()


def test_fast_cycle_anchor_matches_model_initialization():
  model = TransformerModel(
    vocab_size=32,
    d_model=32,
    n_layers=2,
    n_heads=4,
    d_ff=64,
    max_sequence=16,
    attention_type="fast",
  )
  for block in model.blocks:
    assert torch.equal(block.attention.anchor, block.attention.query_key.weight)


def test_gpt_fast_cycle_anchor_matches_model_initialization():
  model = GPT(
    GPTConfig(
      vocab_size=32,
      max_sequence=16,
      d_model=32,
      n_layers=2,
      n_heads=4,
      d_ff=64,
      attention_type="fast",
    )
  )
  for block in model.blocks:
    assert torch.equal(block.attention.anchor, block.attention.query_key.weight)
