import torch

from model_gpt import GPT, GPTConfig


def test_small_gpt_forward_for_all_attention_kinds():
  for attention_type in ["pair", "cyclic", "fast"]:
    model = GPT(
      GPTConfig(
        vocab_size=32,
        max_sequence=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        attention_type=attention_type,
      )
    )
    tokens = torch.randint(0, 32, (2, 16))
    targets = torch.randint(0, 32, (2, 16))
    logits, loss = model(tokens, targets)
    assert logits.shape == (2, 16, 32)
    assert torch.isfinite(loss)
