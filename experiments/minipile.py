import math
import time
from pathlib import Path

import torch
from data import MiniPileSplitStore
from model_gpt import gpt_355m
from util import (
  atomic_json,
  cosine_lr,
  get_autocast,
  load_checkpoint,
  read_json,
  save_checkpoint,
  set_optimizer_lr,
  set_seed,
)


def _batch(store, split, start, batch_size, sequence_length, device):
  return store.sample(
    batch_size, sequence_length, start, split=split, device=device
  )


def _evaluate_gpt(model, store, device, batches, batch_size, sequence_length):
  model.eval()
  total_loss = 0.0
  total_tokens = 0
  available_batches = min(
    batches, store.validation_tokens // (batch_size * sequence_length)
  )
  with torch.no_grad():
    for batch_index in range(available_batches):
      inputs, targets = _batch(
        store,
        "validation",
        batch_index * batch_size * sequence_length,
        batch_size,
        sequence_length,
        device,
      )
      with get_autocast(device):
        _, loss = model(inputs, targets)
      total_loss += loss.item() * targets.numel()
      total_tokens += targets.numel()
  model.train()
  return total_loss / max(1, total_tokens)


def evaluate_gpt_split(
  model,
  store,
  split,
  device,
  batch_size=6,
  sequence_length=1024,
):
  model.eval()
  usable_tokens = len(store.arrays[split]) - 1
  windows = usable_tokens // sequence_length
  total_loss = 0.0
  total_tokens = 0
  with torch.no_grad():
    for window_start in range(0, windows, batch_size):
      current_batch = min(batch_size, windows - window_start)
      token_start = window_start * sequence_length
      if token_start + current_batch * sequence_length + 1 > len(store.arrays[split]):
        break
      inputs, targets = _batch(
        store,
        split,
        token_start,
        current_batch,
        sequence_length,
        device,
      )
      with get_autocast(device):
        _, loss = model(inputs, targets)
      total_loss += loss.item() * targets.numel()
      total_tokens += targets.numel()
  mean_loss = total_loss / max(1, total_tokens)
  return {
    "split": split,
    "cross_entropy": mean_loss,
    "bits_per_token": mean_loss / math.log(2),
    "perplexity": math.exp(mean_loss),
    "tokens_scored": total_tokens,
  }


def train_gpt_minipile(
  output_dir,
  attention_type,
  device,
  token_path,
  batch_size=4,
  gradient_accumulation=16,
  sequence_length=1024,
  learning_rate=6e-4,
  warmup_steps=300,
  total_steps=None,
  checkpoint_every=2000,
  eval_batches=16,
  resume=True,
):
  output_dir = Path(output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  store = MiniPileSplitStore.build(Path(token_path))
  tokens_per_step = batch_size * gradient_accumulation * sequence_length
  if total_steps is None:
    total_steps = store.train_tokens // tokens_per_step
  if total_steps <= 0:
    raise ValueError("training split is smaller than one optimizer step")
  set_seed(1337)
  model = gpt_355m(
    attention_type, vocab_size=store.vocab_size, max_sequence=sequence_length
  ).to(device)
  decay_parameters = [parameter for parameter in model.parameters() if parameter.dim() >= 2]
  no_decay_parameters = [parameter for parameter in model.parameters() if parameter.dim() < 2]
  optimizer = torch.optim.AdamW(
    [
      {"params": decay_parameters, "weight_decay": 0.1},
      {"params": no_decay_parameters, "weight_decay": 0.0},
    ],
    lr=learning_rate,
    betas=(0.9, 0.95),
  )
  checkpoint_path = output_dir / "checkpoint.pt"
  metrics_path = output_dir / "metrics.json"
  start_step = 0
  history = []
  if resume and checkpoint_path.exists():
    start_step, extra = load_checkpoint(
      checkpoint_path, model, optimizer, map_location=device
    )
    history = list(extra.get("history", []))
  started = time.time()
  for step in range(start_step, total_steps):
    set_optimizer_lr(
      optimizer,
      cosine_lr(
        step,
        total_steps,
        learning_rate,
        warmup_steps,
        final_lr=learning_rate * 0.1,
      ),
    )
    optimizer.zero_grad(set_to_none=True)
    step_loss = 0.0
    for micro_step in range(gradient_accumulation):
      token_start = (
        step * tokens_per_step + micro_step * batch_size * sequence_length
      )
      inputs, targets = _batch(
        store, "train", token_start, batch_size, sequence_length, device
      )
      with get_autocast(device):
        _, loss = model(inputs, targets)
        scaled_loss = loss / gradient_accumulation
      scaled_loss.backward()
      step_loss += loss.item() / gradient_accumulation
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if hasattr(model, "update_fast_cycle"):
      model.update_fast_cycle()
    if step % checkpoint_every == 0 or step == total_steps - 1:
      validation_loss = _evaluate_gpt(
        model, store, device, eval_batches, batch_size, sequence_length
      )
      record = {
        "step": step + 1,
        "tokens": min(store.train_tokens, (step + 1) * tokens_per_step),
        "train_loss": step_loss,
        "validation_loss": validation_loss,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "seconds": time.time() - started,
        "fast_cycle": model.fast_cycle_state(),
      }
      history.append(record)
      best_validation_loss = min(
        row["validation_loss"] for row in history
      )
      atomic_json(
        metrics_path,
        {
          "protocol_version": 1,
          "attention_type": attention_type,
          "config": {
            "batch_size": batch_size,
            "gradient_accumulation": gradient_accumulation,
            "sequence_length": sequence_length,
            "tokens_per_step": tokens_per_step,
            "total_steps": total_steps,
            "train_tokens": store.train_tokens,
            "validation_tokens": store.validation_tokens,
          },
          "best_validation_loss": best_validation_loss,
          "history": history,
        },
      )
      save_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler_step=step + 1,
        extra={"attention_type": attention_type, "history": history},
      )
  test_metrics = evaluate_gpt_split(
    model,
    store,
    "test",
    device,
    batch_size=6,
    sequence_length=sequence_length,
  )
  test_metrics.update(
    {
      "arm": attention_type,
      "ckpt_step": total_steps,
      "params_total": sum(parameter.numel() for parameter in model.parameters()),
    }
  )
  metrics = read_json(metrics_path) if metrics_path.exists() else {}
  metrics.update(
    {
      "protocol_version": 2,
      "attention_type": attention_type,
      "config": {
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "sequence_length": sequence_length,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "train_tokens": store.train_tokens,
        "validation_tokens": store.validation_tokens,
        "test_tokens": store.test_tokens,
      },
      "history": history,
      "best_validation_loss": min(row["validation_loss"] for row in history),
      "test_metrics": test_metrics,
    }
  )
  atomic_json(metrics_path, metrics)
  atomic_json(output_dir / "test_metrics.json", test_metrics)
  atomic_json(
    output_dir / "summary.json",
    {
      "protocol_version": 2,
      "arm": attention_type,
      "params_total": test_metrics["params_total"],
      "qk_parameters": model.qk_parameter_count(),
      "steps": total_steps,
      "tokens_seen": min(store.train_tokens, total_steps * tokens_per_step),
      "final_val_bpc": history[-1]["validation_loss"] / math.log(2),
      "test_bpc_per_token": test_metrics["bits_per_token"],
      "test_ppl": test_metrics["perplexity"],
    },
  )
  return history
