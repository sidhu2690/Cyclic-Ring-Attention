import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Subset

from data import (
  AGNewsDataset,
  CIFAR10Dataset,
  FormalLanguageDataset,
  ListOpsDataset,
  generate_mqar_batch,
  mqar_accuracy,
)
from experiments.common import evaluate_classifier, train_classifier
from model import PatchClassifier, TransformerModel
from util import (
  atomic_json,
  get_autocast,
  read_json,
  set_optimizer_lr,
  set_seed,
  shard_items,
)


PROTOCOL_VERSION = 4
MQAR_PROTOCOL_VERSION = 5


MQAR_REGIMES = {
  "A": {"steps": 4000, "learning_rate": 2e-3},
  "C": {"steps": 8000, "learning_rate": 7e-4},
  "H": {"steps": 8000, "learning_rate": 5e-4},
  "L": {"steps": 30000, "learning_rate": 7e-4},
}


def _mqar_model(d_model, n_heads, vocabulary_size, sequence_length, attention_type):
  return TransformerModel(
    vocab_size=vocabulary_size,
    d_model=d_model,
    n_layers=2,
    n_heads=n_heads,
    d_ff=d_model * 4,
    max_sequence=sequence_length,
    attention_type=attention_type,
    causal=True,
    position_encoding="rope",
  )


def train_mqar(
  output_path,
  sequence_pairs,
  d_model,
  n_heads,
  regime,
  attention_type,
  seed,
  device,
  batch_size=128,
  vocabulary_size=256,
  steps_override=None,
  resume=True,
):
  output_path = Path(output_path)
  if resume and output_path.exists():
    saved = read_json(output_path)
    if saved.get("protocol_version") == MQAR_PROTOCOL_VERSION:
      return saved
  set_seed(seed)
  sequence_length = 2 * sequence_pairs + 1
  model = _mqar_model(
    d_model, n_heads, vocabulary_size, sequence_length, attention_type
  ).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=MQAR_REGIMES[regime]["learning_rate"])
  steps = MQAR_REGIMES[regime]["steps"] if steps_override is None else steps_override
  learning_rate = MQAR_REGIMES[regime]["learning_rate"]
  history = []
  started = time.time()
  for step in range(steps):
    set_optimizer_lr(optimizer, learning_rate)
    tokens, targets = generate_mqar_batch(
      batch_size,
      sequence_pairs,
      vocabulary_size,
      seed * 1000003 + step,
      device=device,
    )
    optimizer.zero_grad(set_to_none=True)
    with get_autocast(device, enabled=False):
      logits = model(tokens)
      loss = F.cross_entropy(
        logits.transpose(1, 2), targets, ignore_index=-100
      )
    loss.backward()
    optimizer.step()
    if hasattr(model, "update_fast_cycle"):
      model.update_fast_cycle()
    if step % 500 == 0 or step == steps - 1:
      model.eval()
      eval_examples = 8192 if batch_size >= 128 else 1024
      eval_batch_size = min(1024, eval_examples)
      eval_loss = 0.0
      eval_accuracy = 0.0
      for eval_start in range(0, eval_examples, eval_batch_size):
        current_batch = min(eval_batch_size, eval_examples - eval_start)
        eval_tokens, eval_targets = generate_mqar_batch(
          current_batch,
          sequence_pairs,
          vocabulary_size,
          99173 + seed * 1009 + eval_start,
          device=device,
        )
        with torch.no_grad():
          eval_logits = model(eval_tokens)
          eval_loss += F.cross_entropy(
            eval_logits.transpose(1, 2),
            eval_targets,
            ignore_index=-100,
            reduction="sum",
          ).item()
          eval_accuracy += mqar_accuracy(eval_logits, eval_targets) * current_batch
      eval_loss /= eval_examples
      accuracy = eval_accuracy / eval_examples
      model.train()
      history.append(
        {"step": step, "loss": eval_loss, "accuracy": accuracy}
      )
  result = {
    "protocol_version": MQAR_PROTOCOL_VERSION,
    "config": {
      "sequence_pairs": sequence_pairs,
      "d_model": d_model,
      "n_heads": n_heads,
      "regime": regime,
      "attention_type": attention_type,
      "seed": seed,
      "batch_size": batch_size,
      "vocabulary_size": vocabulary_size,
      "position_encoding": "rope",
    },
    "final": history[-1],
    "history": history,
    "parameters": sum(parameter.numel() for parameter in model.parameters()),
    "qk_parameters": model.qk_parameter_count(),
    "seconds": time.time() - started,
  }
  atomic_json(output_path, result)
  return result


def run_mqar_table(output_path, device, shard_index=0, shard_count=None):
  rows = [
    (8, 64, 4, "C"),
    (8, 128, 8, "C"),
    (8, 256, 16, "C"),
    (8, 256, 16, "L"),
    (8, 512, 32, "C"),
    (8, 512, 32, "H"),
    (8, 512, 32, "L"),
    (10, 64, 4, "A"),
    (10, 64, 4, "C"),
    (10, 128, 8, "C"),
    (10, 256, 16, "C"),
    (10, 256, 16, "L"),
    (10, 512, 32, "C"),
    (10, 512, 32, "H"),
    (10, 512, 32, "L"),
  ]
  runs = [
    (sequence_pairs, d_model, n_heads, regime, attention_type, seed)
    for sequence_pairs, d_model, n_heads, regime in rows
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  ]
  results = []
  for sequence_pairs, d_model, n_heads, regime, attention_type, seed in shard_items(
    runs, shard_index, shard_count
  ):
    name = (
      f"mqar_s{sequence_pairs}_d{d_model}_h{n_heads}_{regime}"
      f"_{attention_type}_seed{seed}"
    )
    results.append(
      train_mqar(
        output_path.parent / f"{name}.json",
        sequence_pairs,
        d_model,
        n_heads,
        regime,
        attention_type,
        seed,
        device,
      )
    )
  atomic_json(
    output_path,
    {"protocol_version": MQAR_PROTOCOL_VERSION, "runs": results},
  )
  return results


def run_mqar_phase_transition(
  output_path, device, shard_index=0, shard_count=None
):
  runs = [
    (attention_type, seed)
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  ]
  results = []
  for attention_type, seed in shard_items(runs, shard_index, shard_count):
    results.append(
      train_mqar(
        output_path.parent / f"mqar_phase_{attention_type}_seed{seed}.json",
        sequence_pairs=4,
        d_model=64,
        n_heads=4,
        regime="C",
        attention_type=attention_type,
        seed=seed,
        device=device,
        batch_size=64,
        vocabulary_size=64,
        steps_override=2500,
      )
    )
  atomic_json(
    output_path,
    {"protocol_version": MQAR_PROTOCOL_VERSION, "runs": results},
  )
  return results


def run_mqar_multitask(
  output_path, device, shard_index=0, shard_count=None
):
  runs = [
    (d_model, n_heads, attention_type, seed)
    for d_model, n_heads in [(64, 4), (128, 8), (256, 16)]
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  ]
  results = []
  for d_model, n_heads, attention_type, seed in shard_items(
    runs, shard_index, shard_count
  ):
    name = (
      f"mqar_multitask_d{d_model}_h{n_heads}_{attention_type}_seed{seed}"
    )
    results.append(
      train_mqar(
        output_path.parent / f"{name}.json",
        sequence_pairs=8,
        d_model=d_model,
        n_heads=n_heads,
        regime="C",
        attention_type=attention_type,
        seed=seed,
        device=device,
        batch_size=128,
        vocabulary_size=8192,
        steps_override=3000,
      )
    )
  atomic_json(
    output_path,
    {"protocol_version": MQAR_PROTOCOL_VERSION, "runs": results},
  )
  return results


def train_formal(
  output_path,
  task,
  d_model,
  n_heads,
  attention_type,
  seed,
  device,
  train_length=64,
  test_length=64,
  train_size=8192,
  validation_size=2048,
  steps=8000,
  eval_every=1000,
  batch_size=128,
  position_encoding="rope",
  resume=True,
):
  output_path = Path(output_path)
  if resume and output_path.exists():
    saved = read_json(output_path)
    if (
      saved.get("protocol_version") == PROTOCOL_VERSION
      and saved.get("config", {}).get("position_encoding") == position_encoding
    ):
      return saved
  vocabulary_size = 4 if task != "listops" else 17
  if task == "listops":
    train_dataset = ListOpsDataset(train_size, seed=seed)
    validation_dataset = ListOpsDataset(validation_size, seed=10000 + seed)
    max_length = 64
  else:
    train_dataset = FormalLanguageDataset(task, train_length, train_size, seed=seed)
    validation_dataset = FormalLanguageDataset(
      task, test_length, validation_size, seed=10000 + seed
    )
    max_length = max(train_length, test_length)
  set_seed(seed)
  model = TransformerModel(
    vocab_size=vocabulary_size,
    d_model=d_model,
    n_layers=2,
    n_heads=n_heads,
    d_ff=d_model * 4,
    max_sequence=max_length,
    num_classes=10 if task == "listops" else 2,
    attention_type=attention_type,
    causal=False,
    position_encoding=position_encoding,
  )
  result = train_classifier(
    model,
    train_dataset,
    validation_dataset,
    device,
    steps=steps,
    batch_size=batch_size,
    learning_rate=7e-4,
    seed=seed,
    eval_every=eval_every,
    checkpoint_path=output_path.with_suffix(".pt"),
  )
  result["config"] = {
    "task": task,
    "d_model": d_model,
    "n_heads": n_heads,
    "attention_type": attention_type,
    "seed": seed,
    "train_length": train_length,
    "test_length": test_length,
    "train_size": train_size,
    "validation_size": validation_size,
    "position_encoding": position_encoding,
  }
  result["protocol_version"] = PROTOCOL_VERSION
  atomic_json(output_path, result)
  return result


def run_formal_battery(output_path, device, shard_index=0, shard_count=None):
  runs = [
    (task, n_heads, attention_type, seed)
    for task in ["first", "parity", "cycle3", "dyck2"]
    for n_heads in [4, 8, 16, 32]
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  ]
  runs.extend(
    ("listops", n_heads, attention_type, seed)
    for n_heads in [4, 8, 16, 32]
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  )
  results = []
  for task, n_heads, attention_type, seed in shard_items(
    runs, shard_index, shard_count
  ):
    name = (
      f"formal_{task}_h{n_heads}_{attention_type}_seed{seed}.json"
      if task != "listops"
      else f"listops_h{n_heads}_{attention_type}_seed{seed}.json"
    )
    results.append(
      train_formal(
        output_path.parent / name,
        task,
        n_heads * 16,
        n_heads,
        attention_type,
        seed,
        device,
      )
    )
  atomic_json(output_path, {"runs": results})
  return results


def run_length_generalization(
  output_path, device, shard_index=0, shard_count=None
):
  runs = [
    (task, n_heads, attention_type, seed, train_length, test_length)
    for task in ["first", "parity", "cycle3", "dyck2"]
    for n_heads in [4, 8, 16, 32]
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
    for train_length in [32, 64]
    for test_length in [32, 64, 128]
  ]
  results = []
  for task, n_heads, attention_type, seed, train_length, test_length in shard_items(
    runs, shard_index, shard_count
  ):
    results.append(
      train_formal(
        output_path.parent / (
          f"length_{task}_h{n_heads}_{attention_type}_seed{seed}"
          f"_train{train_length}_test{test_length}.json"
        ),
        task,
        n_heads * 16,
        n_heads,
        attention_type,
        seed,
        device,
        train_length=train_length,
        test_length=test_length,
        position_encoding="none",
      )
    )
  atomic_json(output_path, {"runs": results})
  return results


TASK_RESULT_VERSION = 2


def _train_monitor_split(dataset, monitor_fraction=0.05):
  monitor_size = max(1, int(len(dataset) * monitor_fraction))
  generator = torch.Generator()
  generator.manual_seed(2026)
  indices = torch.randperm(len(dataset), generator=generator).tolist()
  return (
    Subset(dataset, indices[monitor_size:]),
    Subset(dataset, indices[:monitor_size]),
  )


def _train_realworld(
  model_factory,
  train_dataset,
  monitor_dataset,
  test_dataset,
  device,
  steps,
  batch_size,
  learning_rate,
  seed,
  eval_every,
):
  set_seed(seed)
  model = model_factory()
  result = train_classifier(
    model,
    train_dataset,
    monitor_dataset,
    device,
    steps=steps,
    batch_size=batch_size,
    learning_rate=learning_rate,
    optimizer_type="adamw",
    weight_decay=0.01,
    warmup_steps=100,
    seed=seed,
    eval_every=eval_every,
  )
  result["test_metrics"] = evaluate_classifier(model, test_dataset, device)
  return result


def _task_result(output_path, config, train):
  output_path = Path(output_path)
  if output_path.exists():
    saved = read_json(output_path)
    if (
      saved.get("protocol_version") == TASK_RESULT_VERSION
      and saved.get("config") == config
    ):
      return saved
  result = train()
  result["config"] = config
  result["protocol_version"] = TASK_RESULT_VERSION
  atomic_json(output_path, result)
  return result


def run_ag_news(output_path, device, shard_index=0, shard_count=None):
  results = []
  full_train_dataset = AGNewsDataset("train")
  test_dataset = AGNewsDataset("test")
  train_dataset, monitor_dataset = _train_monitor_split(full_train_dataset)
  runs = [
    (layers, d_model, n_heads, attention_type, seed)
    for layers in [2, 4]
    for d_model, n_heads in [(64, 4), (256, 16)]
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  ]
  for layers, d_model, n_heads, attention_type, seed in shard_items(
    runs, shard_index, shard_count
  ):
    config = {
      "task": "ag_news",
      "layers": layers,
      "d_model": d_model,
      "n_heads": n_heads,
      "attention_type": attention_type,
      "seed": seed,
      "position_encoding": "rope",
      "train_size": len(train_dataset),
      "monitor_size": len(monitor_dataset),
      "test_size": len(test_dataset),
    }
    result_path = output_path.parent / (
      f"ag_news_l{layers}_d{d_model}_h{n_heads}"
      f"_{attention_type}_seed{seed}.json"
    )
    results.append(
      _task_result(
        result_path,
        config,
        lambda: _train_realworld(
          lambda: TransformerModel(
            vocab_size=10000,
            d_model=d_model,
            n_layers=layers,
            n_heads=n_heads,
            d_ff=d_model * 4,
            max_sequence=64,
            num_classes=4,
            attention_type=attention_type,
            causal=False,
            position_encoding="rope",
          ),
          train_dataset,
          monitor_dataset,
          test_dataset,
          device,
          steps=800,
          batch_size=32,
          learning_rate=4e-4,
          seed=seed,
          eval_every=200,
        ),
      )
    )
  atomic_json(
    output_path,
    {"protocol_version": TASK_RESULT_VERSION, "runs": results},
  )
  return results


def run_cifar10(
  output_path,
  device,
  cache_root,
  shard_index=0,
  shard_count=None,
):
  results = []
  full_train_dataset = CIFAR10Dataset(cache_root, train=True)
  test_dataset = CIFAR10Dataset(cache_root, train=False)
  train_dataset, monitor_dataset = _train_monitor_split(full_train_dataset)
  runs = [
    (layers, d_model, n_heads, attention_type, seed)
    for layers in [2, 4]
    for d_model, n_heads in [(64, 4), (256, 16)]
    for attention_type in ["pair", "cyclic", "fast"]
    for seed in [0, 1, 2]
  ]
  for layers, d_model, n_heads, attention_type, seed in shard_items(
    runs, shard_index, shard_count
  ):
    config = {
      "task": "cifar10",
      "layers": layers,
      "d_model": d_model,
      "n_heads": n_heads,
      "attention_type": attention_type,
      "seed": seed,
      "position_encoding": "rope",
      "train_size": len(train_dataset),
      "monitor_size": len(monitor_dataset),
      "test_size": len(test_dataset),
    }
    result_path = output_path.parent / (
      f"cifar10_l{layers}_d{d_model}_h{n_heads}"
      f"_{attention_type}_seed{seed}.json"
    )
    results.append(
      _task_result(
        result_path,
        config,
        lambda: _train_realworld(
          lambda: PatchClassifier(
            image_size=32,
            patch_size=4,
            channels=3,
            d_model=d_model,
            n_layers=layers,
            n_heads=n_heads,
            d_ff=d_model * 4,
            num_classes=10,
            attention_type=attention_type,
            position_encoding="rope",
          ),
          train_dataset,
          monitor_dataset,
          test_dataset,
          device,
          steps=1000,
          batch_size=32,
          learning_rate=4e-4,
          seed=seed,
          eval_every=250,
        ),
      )
    )
  atomic_json(
    output_path,
    {"protocol_version": TASK_RESULT_VERSION, "runs": results},
  )
  return results
