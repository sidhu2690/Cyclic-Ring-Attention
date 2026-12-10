#!/bin/bash
# Duty-cycled 2-arm GPT-2-Medium-class training (pair vs cyclic) on Minipile.
# Cadence: ON_MIN minutes training -> OFF_MIN minutes cooldown, plus a hard
# temperature gate: never start a window while the hottest GPU is >= TEMP_RESUME.
# Every window boundary saves full training state (model+optimizer+step) and the
# next window resumes from it -- no progress is ever lost to a pause.

# interpreters: override with PY=/path/to/python TORCHRUN=/path/to/torchrun bash duty_cycle_2arm.sh
PY=${PY:-python}
TORCHRUN=${TORCHRUN:-torchrun}
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs_mp runs_mp

if [ ! -f data_minipile/train.bin ]; then
  echo "data_minipile/train.bin missing -- run prepare_minipile.py first" ; exit 1
fi

ON_MIN=${ON_MIN:-90}
OFF_MIN=${OFF_MIN:-15}
TEMP_RESUME=${TEMP_RESUME:-78}   # C: hottest-GPU threshold to (re)start a window

gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | sort -n | tail -1; }
log() { echo "[duty $(date '+%d %H:%M:%S')] $*" | tee -a logs_mp/duty.log; }

# GPT-2 Medium shape: L=24, D=1024, H=16, T=1024 | same global batch & LR as the 130M ladder rung
COMMON="--n_layer=24 --n_head=16 --n_embd=1024 --block_size=1024 --data_dir=data_minipile --micro_batch=4 --grad_accum=8 --steps=0 --warmup_iters=300 --ckpt_every=2000 --val_every=500 --window_minutes=$ON_MIN --resume"

run_arm () {
  local name=$1; shift
  local fails=0 rc t t2
  while true; do
    if [ -f runs_mp/$name/summary.json ]; then log "$name already complete"; break; fi
    t=$(gpu_temp)
    if [ "$t" -ge "$TEMP_RESUME" ]; then
      log "$name holding (hottest GPU ${t}C >= ${TEMP_RESUME}C), rechecking in 2 min"
      sleep 120
      continue
    fi
    log "$name window START (temp ${t}C)"
    $TORCHRUN --standalone --nproc_per_node=2 train_3arm.py "$@" $COMMON --out_dir=runs_mp/$name >> logs_mp/${name}.log 2>&1
    rc=$?
    t2=$(gpu_temp)
    if [ -f runs_mp/$name/summary.json ]; then log "$name COMPLETE (temp ${t2}C)"; break; fi
    if [ "$rc" -ne 0 ]; then
      fails=$((fails+1))
      log "$name window ended rc=$rc (fail streak $fails)"
      if [ "$fails" -ge 6 ]; then log "$name ABANDONED after 6 consecutive failed windows"; break; fi
    else
      fails=0
    fi
    log "$name cooldown ${OFF_MIN} min (temp ${t2}C)"
    sleep $((OFF_MIN * 60))
  done
}

log "=== duty-cycled GPT-2-Medium 2-arm run (pair / cyclic, Minipile): ON ${ON_MIN}min / OFF ${OFF_MIN}min, resume gate < ${TEMP_RESUME}C ==="
run_arm pair    --attn_type=pair   --n_head=16
run_arm cyclic  --attn_type=cyclic --n_head=16
log "=== ALL DONE ==="

# audit T2 (documented deviation): val_gen is process-local BY DESIGN --
# after a resume the val stream differs from an uninterrupted run's. Loss
# comparability across arms is unaffected (identical protocol per arm).
# audit T1 (documented deviation): RoPE is nanoGPT's standard 1:1 wpe --
# SplitHalfRoPE was NOT added to the scale model; arms share positional
# machinery and differ only in the attention sublayer. May understate cyclic.
