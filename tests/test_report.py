import json

from report import core_checks_passed, load_suite_runs


def _write(path, payload):
  path.write_text(json.dumps(payload))


def test_load_suite_runs_discovers_and_deduplicates_results(tmp_path):
  result_dir = tmp_path / "suite"
  result_dir.mkdir()
  aggregate_path = result_dir / "suite.json"
  first = {
    "protocol_version": 1,
    "config": {"attention_type": "pair", "seed": 0},
    "final": {"accuracy": 0.8},
  }
  second = {
    "protocol_version": 1,
    "config": {"attention_type": "cyclic", "seed": 0},
    "final": {"accuracy": 0.7},
  }
  _write(result_dir / "pair.json", first)
  _write(result_dir / "cyclic.json", second)
  _write(aggregate_path, {"runs": [first]})

  runs = load_suite_runs(aggregate_path)

  assert len(runs) == 2
  assert {run["config"]["attention_type"] for run in runs} == {"pair", "cyclic"}


def test_load_suite_runs_ignores_environment_files(tmp_path):
  result_dir = tmp_path / "suite"
  result_dir.mkdir()
  aggregate_path = result_dir / "suite.json"
  _write(result_dir / "environment.json", {"device": "cuda:0"})

  assert load_suite_runs(aggregate_path) == []


def test_core_checks_passed():
  theory = {
    "sine_chain": {
      "equal_gradient_deviation": 0.0,
      "unequal_weighted_gradient_deviation": 0.0,
    },
    "gradient_identity": {
      "general_upstream_max_error": 1e-14,
      "cross_entropy_max_error": 1e-15,
      "training_loop_max_error": 1e-15,
    },
    "direct_tying": {
      "properties": {
        "tied_score_is_symmetric": True,
        "tied_diagonal_is_nonnegative": True,
        "tied_score_is_psd": True,
      }
    },
  }
  memory = {
    "results": {
      "pair": {"qk_parameters": 20, "total_parameters": 100},
      "cyclic": {"qk_parameters": 10, "total_parameters": 90},
      "fast": {"qk_parameters": 10, "total_parameters": 90},
    }
  }

  assert core_checks_passed(theory, memory)
