#!/bin/bash
# Waits for cyclic training to finish, then runs the definitive full-test eval
# of both arms in parallel (one per GPU). Exits after the eval is written.
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}  # override: PY=/media/storage/sidhu/HydroGraphNet/hydro/bin/python
LOG=eval_watch.log
echo "[watch $(date '+%d %H:%M')] waiting for runs_mp/cyclic/summary.json" >> $LOG
while [ ! -f runs_mp/cyclic/summary.json ]; do sleep 60; done
sleep 300   # let the duty runner exit, GPUs cool
echo "[watch $(date '+%d %H:%M')] cyclic complete -> launching 2-GPU full-test eval" >> $LOG
CUDA_VISIBLE_DEVICES=0 nohup $PY eval_one.py pair   >> eval_pair.out   2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup $PY eval_one.py cyclic >> eval_cyclic.out 2>&1 &
wait
echo "[watch $(date '+%d %H:%M')] eval complete: $(cat eval_pair.json eval_cyclic.json 2>/dev/null | tr -d '\n')" >> $LOG
