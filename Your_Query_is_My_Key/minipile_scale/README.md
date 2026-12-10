# Minipile scale run (GPT-2 Small class, ~130M) -- pair / cyclic / fastcyclic

First rung of the Minipile scale ladder (second rung = GPT-2 Medium class, see `../gpt2m_scale/`).
Shape: L=14 D=768 H=12 T=1024, V=50257 (GPT-2 BPE). Attention-sublayer-only edits (the paper's
wiring); everything else byte-identical across arms.

## Requirements

`pip install torch numpy tiktoken datasets` (the `datasets` package is only needed for `prepare_minipile.py`; everything else is stdlib + torch/numpy/tiktoken).

## Files

| file | role |
|------|------|
| `model_cyclic.py` | the model (`GPT`, `GPTConfig`); `attn_type` in {`pair`, `cyclic`, `fastcyclic`} |
| `train_3arm.py` | trainer (nanoGPT-derived, DDP, duty-window + full-state resume) |
| `prepare_minipile.py` | builds `train.bin` / `val.bin` / `test.bin` (GPT-2 BPE, 1,696,757,928 train tokens) |
| `duty_cycle_3arm.sh` | thermal duty-cycle runner (90 min ON / 15 min OFF, 78 degC gate); trains pair -> cyclic -> fastcyclic sequentially |
| `eval_testset.py` | deterministic full-pass eval of all 3 arms over the ENTIRE test split (16,537,600 tokens each) |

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
python prepare_minipile.py
PY=<python> TORCHRUN=<torchrun> ON_MIN=90 OFF_MIN=15 TEMP_RESUME=78 bash duty_cycle_3arm.sh
python eval_testset.py
```

## Results

See `../results/minipile_scale/` (summaries, deterministic test-set eval JSON, curves, plot) and
the ladder table in `../results/RESULTS.md`.
Headline (full-test pass): pair 4.26344 bpc vs cyclic 4.26793 (tie, +0.0045) with -8.3M params and
-50% QK; fastcyclic 4.30513. Second rung: cyclic WINS by 0.0983 at 355M (see `../gpt2m_scale/`).
