import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from util import (
  cosine_lr,
  get_autocast,
  save_checkpoint,
  set_optimizer_lr,
  set_seed,
)


def make_optimizer(model, learning_rate, weight_decay=0.0, optimizer_type="adam"):
  if optimizer_type == "adamw":
    return torch.optim.AdamW(
      model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
  return torch.optim.Adam(model.parameters(), lr=learning_rate)


def make_loader(dataset, batch_size, seed, shuffle=True):
  generator = torch.Generator()
  generator.manual_seed(seed)
  return DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=shuffle,
    generator=generator,
    num_workers=0,
    drop_last=True,
  )


def next_batch(loader, iterator):
  try:
    return next(iterator), iterator
  except StopIteration:
    iterator = iter(loader)
    return next(iterator), iterator


def evaluate_classifier(model, dataset, device, batch_size=256):
  model.eval()
  loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
  correct = 0
  total = 0
  loss_sum = 0.0
  with torch.no_grad():
    for inputs, targets in loader:
      inputs = inputs.to(device)
      targets = targets.to(device)
      logits = model(inputs)
      loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
      correct += logits.argmax(dim=-1).eq(targets).sum().item()
      total += targets.numel()
  return {
    "accuracy": correct / max(1, total),
    "loss": loss_sum / max(1, total),
    "count": total,
  }


def evaluate_language_model(model, dataset, device, batch_size=256):
  model.eval()
  loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
  total_loss = 0.0
  total_tokens = 0
  with torch.no_grad():
    for inputs, targets in loader:
      inputs = inputs.to(device)
      targets = targets.to(device)
      output = model(inputs)
      logits = output[0] if isinstance(output, tuple) else output
      loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="sum",
      )
      total_loss += loss.item()
      total_tokens += targets.numel()
  return {
    "cross_entropy": total_loss / max(1, total_tokens),
    "bits_per_byte": total_loss / max(1, total_tokens) / 0.6931471805599453,
    "tokens": total_tokens,
  }


def train_classifier(
  model,
  train_dataset,
  validation_dataset,
  device,
  steps,
  batch_size,
  learning_rate,
  seed,
  optimizer_type="adam",
  weight_decay=0.0,
  warmup_steps=0,
  checkpoint_path=None,
  eval_every=500,
):
  set_seed(seed)
  model.to(device)
  optimizer = make_optimizer(
    model, learning_rate, weight_decay=weight_decay, optimizer_type=optimizer_type
  )
  loader = make_loader(train_dataset, batch_size, seed=seed)
  iterator = iter(loader)
  history = []
  started = time.time()
  for step in range(steps):
    set_optimizer_lr(
      optimizer,
      cosine_lr(step, steps, learning_rate, warmup_steps, final_lr=learning_rate * 0.05),
    )
    (inputs, targets), iterator = next_batch(loader, iterator)
    inputs = inputs.to(device)
    targets = targets.to(device)
    optimizer.zero_grad(set_to_none=True)
    with get_autocast(device, enabled=False):
      logits = model(inputs)
      loss = F.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    if hasattr(model, "update_fast_cycle"):
      model.update_fast_cycle()
    if step % eval_every == 0 or step == steps - 1:
      metrics = evaluate_classifier(model, validation_dataset, device)
      metrics.update({"step": step, "train_loss": loss.item()})
      history.append(metrics)
  result = {
    "final": history[-1],
    "history": history,
    "seconds": time.time() - started,
    "parameters": sum(parameter.numel() for parameter in model.parameters()),
    "qk_parameters": model.qk_parameter_count(),
  }
  if checkpoint_path:
    save_checkpoint(checkpoint_path, model, optimizer, scheduler_step=steps, extra=result)
  return result


def train_language_model(
  model,
  train_dataset,
  validation_dataset,
  device,
  steps,
  batch_size,
  learning_rate,
  seed,
  optimizer_type="adam",
  weight_decay=0.0,
  warmup_steps=0,
  checkpoint_path=None,
  eval_every=500,
):
  set_seed(seed)
  model.to(device)
  optimizer = make_optimizer(
    model, learning_rate, weight_decay=weight_decay, optimizer_type=optimizer_type
  )
  loader = make_loader(train_dataset, batch_size, seed=seed)
  iterator = iter(loader)
  history = []
  started = time.time()
  for step in range(steps):
    set_optimizer_lr(
      optimizer,
      cosine_lr(step, steps, learning_rate, warmup_steps, final_lr=learning_rate * 0.05),
    )
    (inputs, targets), iterator = next_batch(loader, iterator)
    inputs = inputs.to(device)
    targets = targets.to(device)
    optimizer.zero_grad(set_to_none=True)
    with get_autocast(device, enabled=False):
      _, loss = model(inputs, targets)
    loss.backward()
    optimizer.step()
    if hasattr(model, "update_fast_cycle"):
      model.update_fast_cycle()
    if step % eval_every == 0 or step == steps - 1:
      metrics = evaluate_language_model(model, validation_dataset, device)
      metrics.update({"step": step, "train_loss": loss.item()})
      history.append(metrics)
  result = {
    "final": history[-1],
    "history": history,
    "seconds": time.time() - started,
    "parameters": sum(parameter.numel() for parameter in model.parameters()),
    "qk_parameters": model.qk_parameter_count(),
  }
  if checkpoint_path:
    save_checkpoint(checkpoint_path, model, optimizer, scheduler_step=steps, extra=result)
  return result
