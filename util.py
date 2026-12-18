import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
  path = Path(path)
  path.mkdir(parents=True, exist_ok=True)
  return path


def atomic_json(path, payload):
  path = Path(path)
  ensure_dir(path.parent)
  temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
  temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
  temporary.replace(path)


def read_json(path):
  return json.loads(Path(path).read_text())


def count_parameters(module, trainable_only=False):
  return sum(
    parameter.numel()
    for parameter in module.parameters()
    if not trainable_only or parameter.requires_grad
  )


def count_buffers(module):
  return sum(buffer.numel() for buffer in module.buffers())


def format_count(value):
  return f"{value:,}"


def get_device(index=None):
  if not torch.cuda.is_available():
    return torch.device("cpu")
  if index is None:
    return torch.device("cuda")
  return torch.device(f"cuda:{index}")


def get_autocast(device, enabled=True):
  device = torch.device(device)
  if not enabled or device.type != "cuda":
    return nullcontext()
  return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def set_torch_defaults():
  torch.set_float32_matmul_precision("high")
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True


def cosine_lr(step, total_steps, peak_lr, warmup_steps, final_lr=0.0):
  if step < warmup_steps:
    return peak_lr * float(step + 1) / float(max(1, warmup_steps))
  progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
  progress = min(1.0, max(0.0, progress))
  cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
  return final_lr + (peak_lr - final_lr) * cosine


def set_optimizer_lr(optimizer, learning_rate):
  for group in optimizer.param_groups:
    group["lr"] = learning_rate


def save_checkpoint(path, model, optimizer, scheduler_step=0, extra=None):
  path = Path(path)
  ensure_dir(path.parent)
  payload = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict() if optimizer is not None else None,
    "scheduler_step": scheduler_step,
    "extra": extra or {},
  }
  temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
  torch.save(payload, temporary)
  temporary.replace(path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
  payload = torch.load(path, map_location=map_location, weights_only=False)
  model.load_state_dict(payload["model"])
  if optimizer is not None and payload.get("optimizer") is not None:
    optimizer.load_state_dict(payload["optimizer"])
  return payload.get("scheduler_step", 0), payload.get("extra", {})


def batch_metrics(logits, targets):
  predictions = logits.argmax(dim=-1)
  correct = predictions.eq(targets)
  return {
    "accuracy": correct.float().mean().item(),
    "loss": torch.nn.functional.cross_entropy(logits, targets).item(),
  }


def parameter_summary(module, qk_parameter_count=None):
  summary = {
    "total_parameters": count_parameters(module),
    "trainable_parameters": count_parameters(module, trainable_only=True),
    "buffer_values": count_buffers(module),
  }
  if qk_parameter_count is not None:
    summary["qk_parameters"] = qk_parameter_count
  return summary


class Stopwatch:
  def __init__(self):
    self.start = time.time()

  def seconds(self):
    return time.time() - self.start


def environment_summary():
  return {
    "python": os.sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
  }


def write_text(path, text):
  path = Path(path)
  ensure_dir(path.parent)
  path.write_text(text)


def tuple_key(value):
  return "-".join(str(item) for item in value)


def shard_items(items, shard_index=0, shard_count=None):
  items = list(items)
  if shard_count is None:
    return items
  if shard_count <= 0:
    raise ValueError("shard_count must be positive")
  if shard_index < 0 or shard_index >= shard_count:
    raise ValueError("shard_index must be in [0, shard_count)")
  return items[shard_index::shard_count]
