# GPT-2 Medium class (355M) -- pair vs cyclic, 2-arm run

Second rung of the Minipile scale ladder (first rung = 130M class, see `../minipile_scale/`).
Same attention-only edits as the paper; everything else byte-identical across arms.

## Requirements

`pip install torch numpy tiktoken datasets` (the `datasets` package is only needed for `prepare_minipile.py`; everything else is stdlib + torch/numpy/tiktoken).

## Files

| file | role |
|------|------|
| `model_cyclic.py` | the model (`GPT`, `GPTConfig`); `attn_type` in {`pair`, `cyclic`} — pair = dense per-head W_Q/W_K, cyclic = shared QK + cyclic head-roll ring |
| `train_3arm.py` | trainer (nanoGPT-derived, DDP, duty-window + full-state resume); the 2-arm run uses `--attn_type` + `--n_layer 24 --n_embd 1024 --n_head 16 --block_size 1024` |
| `prepare_minipile.py` | builds `train.bin` / `val.bin` / `test.bin` (GPT-2 BPE, 1,696,757,928 train tokens) |
| `duty_cycle_2arm.sh` | thermal duty-cycle runner (90 min ON / 15 min OFF, 78 degC gate), trains pair then cyclic sequentially |
| `eval_when_done.sh` | ops helper: waits for training to finish, then auto-launches the two `eval_one.py` instances (one per GPU) |
| `eval_one.py` | deterministic full-pass eval of one checkpoint over the ENTIRE test split (16,537,600 tokens); run one instance per GPU |

## Data-semantics note (post-review, IMPORTANT)

The committed scale runs were produced by a trainer whose DDP ranks drew **identical** batches
and whose data stream restarted at every duty-window boundary, so each run saw roughly one
window's worth (~0.1-0.2B) of *unique* tokens replayed across windows -- far from the claimed
1.7B-token epoch. Arm-vs-arm comparisons remain valid (all arms replayed identically).
The trainer on main is fixed (step-derived per-rank batch seeds -- resume- and replay-proof,
true-epoch auto-steps, `epoch_fraction` in summaries) -- re-runs with it are genuine single passes.

## Curve-header note

The committed `curves/*.jsonl` files start with an `event: "start"` row per duty-window whose
`args` include a legacy `ff_dim` field (0/None = stock 4*n_embd MLP). That option was stripped
from the published trainer afterward (it belonged to a parameter-matching probe that was
excluded from all published comparisons); the field in the headers is inert and retained only
for provenance of those logs.

## Reproduce

```bash
python prepare_minipile.py                 # one-time data prep
PY=<python> TORCHRUN=<torchrun> ON_MIN=90 OFF_MIN=15 TEMP_RESUME=78 bash duty_cycle_2arm.sh
CUDA_VISIBLE_DEVICES=0 python eval_one.py pair
CUDA_VISIBLE_DEVICES=1 python eval_one.py cyclic
```

## Results

See `../results/gpt2m_scale/` (summaries, deterministic test-set eval JSON, training curves, plots)
and the ladder table in `../results/RESULTS.md`.
Headline: cyclic 6.66656 bpc vs pair 6.76483 bpc on the full test pass — cyclic wins by 0.0983
with -25.2M params (-7.1%) and -50% QK params.
