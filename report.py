"""Aggregate reproduction JSON files into a compact audit report."""

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from model_gpt import gpt_355m
from util import atomic_json, read_json


EXPECTED_RUNS = {
  "mqar_table": 135,
  "mqar_phase": 9,
  "mqar_multitask": 27,
  "formal_battery": 180,
  "length_generalization": 864,
  "char_lm": 21,
  "ag_news": 36,
  "cifar10": 36,
}


def sample_stats(values):
  return {
    "mean": statistics.fmean(values),
    "sample_sd": statistics.stdev(values) if len(values) > 1 else 0.0,
    "minimum": min(values),
    "maximum": max(values),
    "count": len(values),
  }


def final_metric(run, metric):
  if "test_metrics" in run:
    return float(run["test_metrics"][metric])
  return float(run["final"][metric])


def load_suite_runs(path):
  path = Path(path)
  runs = []
  seen = set()

  def add(run):
    key = json.dumps(
      {
        "config": run.get("config", {}),
        "protocol_version": run.get("protocol_version"),
      },
      sort_keys=True,
    )
    if key not in seen:
      seen.add(key)
      runs.append(run)

  if path.exists():
    for run in read_json(path).get("runs", []):
      add(run)
  for candidate in sorted(path.parent.glob("*.json")):
    if candidate.name in {path.name, "environment.json", "summary.json"}:
      continue
    run = read_json(candidate)
    if "config" in run and "final" in run:
      add(run)
  return runs


def aggregate_suite(
  path,
  metric,
  group_fields,
  expected_runs,
  protocol_version,
  position_encoding,
):
  path = Path(path)
  raw_runs = load_suite_runs(path)
  if not raw_runs:
    return {
      "metric": metric,
      "raw_run_count": 0,
      "valid_run_count": 0,
      "invalid_run_count": 0,
      "expected_runs": expected_runs,
      "available": False,
      "complete": False,
      "groups": [],
    }
  runs = []
  for run in raw_runs:
    config = run.get("config", {})
    if run.get("protocol_version") != protocol_version:
      continue
    if config.get("position_encoding") != position_encoding:
      continue
    runs.append(run)
  groups = {}
  for run in runs:
    config = run["config"]
    key = tuple(config[field] for field in group_fields)
    groups.setdefault(key, []).append(final_metric(run, metric))
  rows = []
  for key, values in sorted(groups.items(), key=lambda item: item[0]):
    row = dict(zip(group_fields, key))
    row.update(sample_stats(values))
    rows.append(row)
  invalid_runs = len(raw_runs) - len(runs)
  return {
    "metric": metric,
    "raw_run_count": len(raw_runs),
    "valid_run_count": len(runs),
    "invalid_run_count": invalid_runs,
    "expected_runs": expected_runs,
    "available": True,
    "complete": len(raw_runs) == expected_runs and len(runs) == expected_runs,
    "groups": rows,
  }


def gpt_summary(root):
  arms = {}
  for attention_type in ["pair", "cyclic"]:
    metrics_path = (
      root
      / f"gpt_{attention_type}"
      / "gpt_minipile"
      / attention_type
      / "metrics.json"
    )
    if metrics_path.exists():
      payload = read_json(metrics_path)
    else:
      reference_dir = root / "reference_gpt" / attention_type
      summary_path = reference_dir / "summary.json"
      test_path = reference_dir / "test_metrics.json"
      if not summary_path.exists() or not test_path.exists():
        continue
      reference = read_json(summary_path)
      training_path = reference_dir / "training.jsonl"
      if training_path.exists():
        validation_history = [
          {
            "step": row["step"] + 1,
            "validation_loss": row["val_loss"],
          }
          for row in (
            json.loads(line) for line in training_path.read_text().splitlines()
          )
          if "val_loss" in row
        ]
      else:
        validation_history = [
          {
            "step": reference["steps"],
            "validation_loss": reference["final_val_bpc"] * math.log(2),
          }
        ]
      payload = {
        "protocol_version": 2,
        "history": validation_history,
        "config": {
          "total_steps": reference["steps"],
          "train_tokens": reference["tokens_seen"],
        },
        "test_metrics": read_json(test_path),
      }
    if payload.get("protocol_version") not in {1, 2}:
      continue
    history = payload["history"]
    model = gpt_355m(attention_type)
    losses = [row["validation_loss"] for row in history]
    best_index = min(range(len(losses)), key=losses.__getitem__)
    test_metrics = payload.get("test_metrics", {})
    test_bpc = test_metrics.get(
      "test_bpc_per_token", test_metrics.get("bits_per_token")
    )
    steps_logged = history[-1]["step"]
    total_steps = payload["config"]["total_steps"]
    arms[attention_type] = {
      "parameters": sum(parameter.numel() for parameter in model.parameters()),
      "qk_parameters": model.qk_parameter_count(),
      "steps_logged": steps_logged,
      "total_steps": total_steps,
      "train_tokens": payload["config"]["train_tokens"],
      "latest_validation_loss": losses[-1],
      "latest_validation_bpc": losses[-1] / math.log(2),
      "latest_validation_step": history[-1]["step"],
      "best_validation_loss": min(losses),
      "best_validation_bpc": min(losses) / math.log(2),
      "best_validation_step": history[best_index]["step"],
      "test_bpc_per_token": test_bpc,
      "test_perplexity": test_metrics.get(
        "test_ppl", test_metrics.get("perplexity")
      ),
      "complete": steps_logged >= total_steps and test_bpc is not None,
    }
  return arms


def theory_summary(root):
  result = {}
  for name in ["sine_chain", "gradient_identity", "direct_tying"]:
    path = root / "theory" / f"{name}.json"
    result[name] = read_json(path) if path.exists() else None
  return result


def memory_summary(root):
  path = root / "memory" / "memory.json"
  return read_json(path) if path.exists() else None


def core_checks_passed(theory, memory):
  if not all(value is not None for value in theory.values()) or memory is None:
    return False
  sine_passed = (
    theory["sine_chain"]["equal_gradient_deviation"] < 1e-12
    and theory["sine_chain"]["unequal_weighted_gradient_deviation"] < 1e-12
  )
  gradient = theory["gradient_identity"]
  gradient_passed = (
    gradient["general_upstream_max_error"] < 1e-10
    and gradient["cross_entropy_max_error"] < 1e-10
    and gradient["training_loop_max_error"] < 1e-10
  )
  tying_passed = all(theory["direct_tying"]["properties"].values())
  counts = memory["results"]
  memory_passed = (
    counts["pair"]["qk_parameters"] == 2 * counts["cyclic"]["qk_parameters"]
    and counts["fast"]["qk_parameters"] == counts["cyclic"]["qk_parameters"]
    and counts["pair"]["total_parameters"] > counts["cyclic"]["total_parameters"]
  )
  return sine_passed and gradient_passed and tying_passed and memory_passed


def build_report(root):
  root = Path(root)
  theory = theory_summary(root)
  memory = memory_summary(root)
  suites = {
    "mqar_table": aggregate_suite(
      root / "mqar_table" / "mqar_table.json",
      "accuracy",
      ["sequence_pairs", "d_model", "n_heads", "regime", "vocabulary_size", "attention_type"],
      EXPECTED_RUNS["mqar_table"],
      5,
      "rope",
    ),
    "mqar_phase": aggregate_suite(
      root / "mqar_phase" / "mqar_phase.json",
      "accuracy",
      ["sequence_pairs", "d_model", "n_heads", "regime", "vocabulary_size", "attention_type"],
      EXPECTED_RUNS["mqar_phase"],
      5,
      "rope",
    ),
    "mqar_multitask": aggregate_suite(
      root / "mqar_multitask" / "mqar_multitask.json",
      "accuracy",
      ["sequence_pairs", "d_model", "n_heads", "regime", "vocabulary_size", "attention_type"],
      EXPECTED_RUNS["mqar_multitask"],
      5,
      "rope",
    ),
    "formal_battery": aggregate_suite(
      root / "formal" / "formal_battery.json",
      "accuracy",
      ["task", "d_model", "n_heads", "attention_type", "train_length", "test_length"],
      EXPECTED_RUNS["formal_battery"],
      4,
      "rope",
    ),
    "length_generalization": aggregate_suite(
      root / "length" / "length_generalization.json",
      "accuracy",
      ["task", "d_model", "n_heads", "attention_type", "train_length", "test_length"],
      EXPECTED_RUNS["length_generalization"],
      4,
      "none",
    ),
    "char_lm": aggregate_suite(
      root / "char_lm" / "char_lm.json",
      "cross_entropy",
      ["attention_type", "n_heads", "d_model", "d_ff"],
      EXPECTED_RUNS["char_lm"],
      2,
      "rope",
    ),
    "ag_news": aggregate_suite(
      root / "ag_news" / "ag_news.json",
      "accuracy",
      ["layers", "d_model", "n_heads", "attention_type"],
      EXPECTED_RUNS["ag_news"],
      2,
      "rope",
    ),
    "cifar10": aggregate_suite(
      root / "cifar10" / "cifar10.json",
      "accuracy",
      ["layers", "d_model", "n_heads", "attention_type"],
      EXPECTED_RUNS["cifar10"],
      2,
      "rope",
    ),
  }
  gpt = gpt_summary(root)
  core_checks_complete = all(value is not None for value in theory.values()) and (
    memory is not None
  )
  core_checks_passed_result = core_checks_passed(theory, memory)
  return {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "results_dir": str(root),
    "theory": theory,
    "memory": memory,
    "suites": suites,
    "gpt_minipile": gpt,
    "core_checks_complete": core_checks_complete,
    "core_checks_passed": core_checks_passed_result,
    "all_experiments_complete": (
      core_checks_complete
      and all(suite["complete"] for suite in suites.values())
      and set(gpt) == {"pair", "cyclic"}
      and all(arm["complete"] for arm in gpt.values())
    ),
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--results-dir", default="results/v2")
  parser.add_argument("--output", default="results/v2/summary.json")
  arguments = parser.parse_args()
  report = build_report(arguments.results_dir)
  atomic_json(arguments.output, report)
  print(
    f"wrote {arguments.output}; complete={report['all_experiments_complete']}",
    flush=True,
  )


if __name__ == "__main__":
  main()
