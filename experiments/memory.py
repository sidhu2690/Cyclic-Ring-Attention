import time

import torch

from model import TransformerModel
from util import atomic_json, set_seed


def run_memory_benchmark(output_path, device, batch_size=16, sequence_length=256):
  results = {}
  for attention_type in ["pair", "cyclic", "fast"]:
    set_seed(0)
    model = TransformerModel(
      vocab_size=256,
      d_model=512,
      n_layers=2,
      n_heads=32,
      d_ff=1024,
      max_sequence=sequence_length,
      attention_type=attention_type,
      causal=True,
      tie_output=False,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    tokens = torch.randint(0, 256, (batch_size, sequence_length), device=device)
    targets = torch.randint(0, 256, (batch_size, sequence_length), device=device)
    if device.type == "cuda":
      torch.cuda.empty_cache()
      torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    logits = model(tokens)
    loss = torch.nn.functional.cross_entropy(
      logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
    )
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
      torch.cuda.synchronize()
      peak_bytes = torch.cuda.max_memory_allocated(device)
    else:
      peak_bytes = None
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    qk_parameters = model.qk_parameter_count()
    parameter_bytes = total_parameters * 4
    adam_state_bytes = total_parameters * 8
    results[attention_type] = {
      "total_parameters": total_parameters,
      "qk_parameters": qk_parameters,
      "parameter_mib": parameter_bytes / (1024 ** 2),
      "adam_m_plus_v_mib": adam_state_bytes / (1024 ** 2),
      "peak_allocated_bytes": peak_bytes,
      "loss": loss.item(),
      "seconds": time.time() - started,
    }
  result = {
    "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    "batch_size": batch_size,
    "sequence_length": sequence_length,
    "vocab_size": 256,
    "d_model": 512,
    "n_layers": 2,
    "n_heads": 32,
    "d_ff": 1024,
    "results": results,
  }
  atomic_json(output_path, result)
  return result
