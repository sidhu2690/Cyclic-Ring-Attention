import argparse
from pathlib import Path

import torch

from data import MiniPileSplitStore
from experiments.char_lm import run_character_language_model
from experiments.memory import run_memory_benchmark
from experiments.minipile import train_gpt_minipile
from experiments.tasks import (
  run_ag_news,
  run_cifar10,
  run_formal_battery,
  run_length_generalization,
  run_mqar_multitask,
  run_mqar_phase_transition,
  run_mqar_table,
)
from experiments.theory import (
  run_direct_tying,
  run_gradient_identity,
  run_sine_chain,
)
from util import atomic_json, environment_summary, set_torch_defaults


def parse_device(value):
  if value == "cpu":
    return torch.device("cpu")
  return torch.device(value)


def resolve_data_path(value):
  path = Path(value)
  if path.suffix == ".bin":
    return path.parent / path.stem
  return path


def run_theory(output_dir):
  output_dir = Path(output_dir)
  return {
    "sine_chain": run_sine_chain(output_dir / "sine_chain.json"),
    "gradient_identity": run_gradient_identity(output_dir / "gradient_identity.json"),
    "direct_tying": run_direct_tying(output_dir / "direct_tying.json"),
  }


def run_gpt(output_dir, token_path, attention_types, device):
  output_dir = Path(output_dir)
  data_path = resolve_data_path(token_path)
  store = MiniPileSplitStore.build(data_path)
  results = {}
  for attention_type in attention_types:
    results[attention_type] = train_gpt_minipile(
      output_dir / attention_type,
      attention_type,
      device,
      data_path,
    )
  return results


def attention_kinds(value):
  aliases = {
    "normal": "pair",
    "fast-cyclic": "fast",
    "fastcyclic": "fast",
  }
  if value == "all":
    return ["pair", "cyclic", "fast"]
  return [aliases.get(value, value)]


def main():
  parser = argparse.ArgumentParser(description="Cyclic-ring attention reproduction suite")
  parser.add_argument(
    "command",
    choices=[
      "smoke",
      "theory",
      "memory",
      "char-lm",
      "mqar",
      "mqar-phase",
      "mqar-multitask",
      "formal",
      "length",
      "ag-news",
      "cifar10",
      "gpt-minipile",
      "prepare-minipile",
      "all",
    ],
  )
  parser.add_argument("--output-dir", default="results")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--cache-dir", default="cache")
  parser.add_argument("--token-path", default="cache/minipile")
  parser.add_argument("--shard-index", type=int, default=0)
  parser.add_argument("--shard-count", type=int)
  parser.add_argument(
    "--attention",
    default="all",
    choices=[
      "pair",
      "normal",
      "cyclic",
      "fast",
      "fast-cyclic",
      "fastcyclic",
      "all",
    ],
  )
  arguments = parser.parse_args()
  if arguments.shard_count is not None:
    if arguments.shard_count <= 0:
      parser.error("--shard-count must be positive")
    if arguments.shard_index < 0 or arguments.shard_index >= arguments.shard_count:
      parser.error("--shard-index must be in [0, --shard-count)")
  set_torch_defaults()
  device = parse_device(arguments.device)
  output_dir = Path(arguments.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  summary = environment_summary()
  summary.update({"command": arguments.command, "device": str(device)})
  atomic_json(output_dir / "environment.json", summary)
  if arguments.command == "theory":
    run_theory(output_dir)
  elif arguments.command == "memory":
    run_memory_benchmark(output_dir / "memory.json", device)
  elif arguments.command == "char-lm":
    run_character_language_model(
      output_dir / "char_lm.json",
      device,
      Path(arguments.cache_dir) / "character_corpus",
      shard_index=arguments.shard_index,
      shard_count=arguments.shard_count,
    )
  elif arguments.command == "mqar":
    run_mqar_table(
      output_dir / "mqar_table.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "mqar-phase":
    run_mqar_phase_transition(
      output_dir / "mqar_phase.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "mqar-multitask":
    run_mqar_multitask(
      output_dir / "mqar_multitask.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "formal":
    run_formal_battery(
      output_dir / "formal_battery.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "length":
    run_length_generalization(
      output_dir / "length_generalization.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "ag-news":
    run_ag_news(
      output_dir / "ag_news.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "cifar10":
    run_cifar10(
      output_dir / "cifar10.json",
      device,
      arguments.cache_dir,
      arguments.shard_index,
      arguments.shard_count,
    )
  elif arguments.command == "prepare-minipile":
    MiniPileSplitStore.build(resolve_data_path(arguments.token_path))
  elif arguments.command == "gpt-minipile":
    run_gpt(
      output_dir / "gpt_minipile",
      arguments.token_path,
      attention_kinds(arguments.attention),
      device,
    )
  elif arguments.command == "smoke":
    run_theory(output_dir / "smoke")
    run_memory_benchmark(output_dir / "smoke" / "memory.json", device)
  elif arguments.command == "all":
    run_theory(output_dir)
    run_memory_benchmark(output_dir / "memory.json", device)
    run_character_language_model(
      output_dir / "char_lm.json",
      device,
      Path(arguments.cache_dir) / "character_corpus",
      shard_index=arguments.shard_index,
      shard_count=arguments.shard_count,
    )
    run_mqar_table(
      output_dir / "mqar_table.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_mqar_phase_transition(
      output_dir / "mqar_phase.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_mqar_multitask(
      output_dir / "mqar_multitask.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_formal_battery(
      output_dir / "formal_battery.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_length_generalization(
      output_dir / "length_generalization.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_ag_news(
      output_dir / "ag_news.json",
      device,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_cifar10(
      output_dir / "cifar10.json",
      device,
      arguments.cache_dir,
      arguments.shard_index,
      arguments.shard_count,
    )
    run_gpt(output_dir / "gpt_minipile", arguments.token_path, ["pair", "cyclic"], device)
  print(f"completed {arguments.command} on {device}", flush=True)


if __name__ == "__main__":
  main()
