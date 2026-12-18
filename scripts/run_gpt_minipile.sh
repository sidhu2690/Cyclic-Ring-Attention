#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/media/storage/sidhu/HydroGraphNet/hydro/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-results/gpt_minipile_reproduction}"
TOKEN_PATH="${TOKEN_PATH:-cache/minipile}"
WORK_SECONDS="${WORK_SECONDS:-5400}"
COOLDOWN_SECONDS="${COOLDOWN_SECONDS:-600}"
TEMPERATURE_THRESHOLD="${TEMPERATURE_THRESHOLD:-95}"

cd "$ROOT"
mkdir -p "$RESULT_ROOT" logs

run_arm() {
  local gpu_index="$1"
  local attention_type="$2"
  "$PYTHON" thermal.py \
    --gpu-index "$gpu_index" \
    --temperature-threshold "$TEMPERATURE_THRESHOLD" \
    --work-seconds "$WORK_SECONDS" \
    --cooldown-seconds "$COOLDOWN_SECONDS" \
    -- "$PYTHON" main.py gpt-minipile \
      --attention "$attention_type" \
      --device cuda:0 \
      --output-dir "$RESULT_ROOT/gpt_$attention_type" \
      --token-path "$TOKEN_PATH" \
      > "logs/gpt_${attention_type}.log" 2>&1
}

run_arm 0 pair &
pair_pid=$!
run_arm 1 cyclic &
cyclic_pid=$!

trap 'kill "$pair_pid" "$cyclic_pid" 2>/dev/null || true' INT TERM EXIT
wait "$pair_pid"
wait "$cyclic_pid"
trap - INT TERM EXIT

"$PYTHON" report.py \
  --results-dir "$RESULT_ROOT" \
  --output "$RESULT_ROOT/summary.json"
