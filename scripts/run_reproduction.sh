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

run_suite() {
  local gpu_index="$1"
  local name="$2"
  shift 2
  "$PYTHON" thermal.py \
    --gpu-index "$gpu_index" \
    --temperature-threshold "$TEMPERATURE_THRESHOLD" \
    --work-seconds "$WORK_SECONDS" \
    --cooldown-seconds "$COOLDOWN_SECONDS" \
    -- "$PYTHON" main.py "$@" \
      --device cuda:0 \
      --output-dir "$RESULT_ROOT/$name" \
      > "logs/reproduction_${name}.log" 2>&1
}

(
  run_suite 0 mqar_table mqar
  run_suite 0 mqar_phase mqar-phase
  run_suite 0 mqar_multitask mqar-multitask
  run_suite 0 formal formal
) &
gpu0_pid=$!

(
  run_suite 1 char_lm char-lm
  run_suite 1 ag_news ag-news
  run_suite 1 cifar10 cifar10
  run_suite 1 length length
) &
gpu1_pid=$!

trap 'kill "$gpu0_pid" "$gpu1_pid" 2>/dev/null || true' INT TERM EXIT
wait "$gpu0_pid"
wait "$gpu1_pid"
trap - INT TERM EXIT

"$PYTHON" report.py \
  --results-dir "$RESULT_ROOT" \
  --output "$RESULT_ROOT/summary.json"
