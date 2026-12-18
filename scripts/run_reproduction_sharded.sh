#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/media/storage/sidhu/HydroGraphNet/hydro/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-results/reproduction_v1}"
WORK_SECONDS="${WORK_SECONDS:-5400}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-600}"
TEMPERATURE_THRESHOLD="${TEMPERATURE_THRESHOLD:-97}"

cd "$ROOT"
mkdir -p "$RESULT_ROOT" logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

"$PYTHON" main.py theory --output-dir "$RESULT_ROOT/theory"
"$PYTHON" main.py memory --device cuda:0 --output-dir "$RESULT_ROOT/memory"

run_worker() {
  local gpu_index="$1"
  local shard_index="$2"
  local suites=(
    "char-lm:char_lm"
    "mqar:mqar_table"
    "mqar-phase:mqar_phase"
    "mqar-multitask:mqar_multitask"
    "formal:formal"
    "length:length"
    "ag-news:ag_news"
    "cifar10:cifar10"
  )
  local entry
  local command
  local name
  for entry in "${suites[@]}"; do
    command="${entry%%:*}"
    name="${entry#*:}"
    "$PYTHON" thermal.py \
      --gpu-index "$gpu_index" \
      --temperature-threshold "$TEMPERATURE_THRESHOLD" \
      --work-seconds "$WORK_SECONDS" \
      --cooldown-seconds "$COOLDOWN_SECONDS" \
      -- "$PYTHON" main.py "$command" \
        --device cuda:0 \
        --shard-index "$shard_index" \
        --shard-count 2 \
        --output-dir "$RESULT_ROOT/$name" \
        > "logs/sharded_${name}_gpu${gpu_index}.log" 2>&1
  done
}

run_worker 0 0 &
gpu0_pid=$!
run_worker 1 1 &
gpu1_pid=$!

trap 'kill "$gpu0_pid" "$gpu1_pid" 2>/dev/null || true' INT TERM EXIT
wait "$gpu0_pid"
wait "$gpu1_pid"
trap - INT TERM EXIT

"$PYTHON" report.py \
  --results-dir "$RESULT_ROOT" \
  --output "$RESULT_ROOT/summary.json"
