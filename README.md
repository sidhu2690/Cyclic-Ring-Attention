# Cyclic-Ring-Attention

[![arXiv](https://img.shields.io/badge/arXiv-2611.38680-b31b1b.svg)](https://arxiv.org/abs/2611.38680)

**An implementation of Cross-Head Cyclic Ring Attention**, based on the work:

**Your Query is My Key: Halving Attention Parameters via Cross-Head Cyclic Rings**

**Author:** Sidharth S. S.

**Paper:** [arXiv:2611.38680](https://arxiv.org/abs/2611.38680)

<img width="1580" height="705" alt="Screenshot 2026-11-30 232422" src="https://github.com/user-attachments/assets/2b50c50c-a82d-4b5e-92e7-166898529247" />

## Overview

Cyclic-Ring-Attention implements an alternative parameterisation of multi-head self-attention that reduces the number of Query and Key projection parameters by **50%**.

In conventional multi-head attention, every head maintains independent Query and Key projection matrices. However, Query and Key projections interact through their product when computing attention scores. This creates redundancy in their parameterisation.

Instead of learning independent Query and Key projections for every head, the cyclic-ring construction uses a single projection per head and shares these projections across neighbouring heads through a cyclic arrangement.

This reduces the Query-Key parameter count by half while retaining the ability to compute attention scores across all heads.

## The Core Idea

### Conventional Multi-Head Attention

For each head $(h)$, conventional attention independently computes:

$$
Q_h = XW_h^Q
$$

$$
K_h = XW_h^K
$$

The attention scores are then calculated as:

$$
S_h = \frac{Q_hK_h^T}{\sqrt{d_k}}
$$

Each head therefore requires two independent projection matrices:

- Query projection: $(W_h^Q)$
- Key projection: $(W_h^K)$

For $(H)$ heads, this requires $(2H)$ projection matrices.

### Cross-Head Cyclic Ring Attention

In the cyclic construction, each head has only one projection matrix, $(W_h)$.

The Query and Key representations are formed using neighbouring projections in a cyclic ring:

$$
Q_h = XW_h
$$

$$
K_h = XW_{(h+1)\bmod H}
$$

The attention score becomes:

$$
S_h =
\frac{
(XW_h)(XW_{(h+1)\bmod H})^T
}{
\sqrt{d_k}
}
$$

The final head connects back to the first head, completing the cyclic structure.

Consequently, every projection participates in two neighbouring head interactions, eliminating the need for separate Query and Key projection matrices.

## Parameter Reduction

For a model with $(H)$ attention heads and head dimension $(d_k)$:

| Architecture | Q/K Parameters |
|---|---:|
| Conventional Multi-Head Attention | $2 \times H \times d_{\text{model}} \times d_k$ |
| Cyclic-Ring Attention | $H \times d_{\text{model}} \times d_k$ |

This gives a **50% reduction in Query-Key projection parameters**, without introducing additional projection parameters.


## Known issues & honest caveats (post-review)

An independent code review (Dec 2026) surfaced real defects. All code-level fixes are applied
on main; **the committed result JSONs/logs are the ORIGINAL runs and are kept unchanged for
provenance** until the corrected re-runs replace them. What this means per result:

1. **Scale-ladder runs (130M/355M) saw far less than one epoch of unique tokens.** The trainer
   seeded `torch.manual_seed` globally, so both DDP ranks drew identical batches AND the data
   stream restarted at every duty-window boundary: each run saw roughly one window's worth of
   unique data (~0.1-0.2B tokens) replayed across all windows (refinement due to the round-3
   review). The pairing between arms was fair (all arms replayed identically), so the
   *pair-vs-cyclic comparisons* stand; absolute "1 epoch / 1.7B tokens" statements were wrong.
   Fixed trainer: train batches derive their RNG seed from (seed, rank, step, micro) -- a pure
   function of the step index, so any resume continues the exact stream with no replay and no
   RNG state to checkpoint -- plus true-epoch auto-steps; summaries report `tokens_seen` +
   `epoch_fraction`.
2. **FastCyclic's gate was not checkpoint-resilient.** `gamma_bar`/anchor lived outside the
   state dict, so every duty-cycle resume silently reset the gate to plain cyclic (the 130M
   fastcyclic run crossed 9 window boundaries). Fixed: persistent `w0` buffer + serialized
   gate state in every checkpoint, restored on resume.
3. **FastCyclic train/eval mismatch.** Training used `W_eff = W0 + gamma*(W-W0)` but the saved
   raw weights were evaluated without it (final gamma_bar was 1.0453 -> ~+9% logit scale at
   eval). Fixed: `w_eff` is applied in eval too, and the final checkpoint **folds** `W_eff`
   into the raw weights, so the saved network IS the trained network.
   -> The committed fastcyclic numbers (130M ladder, multitask, charLM) carry this confound.
4. **`express_formal` (non-PV) cycle3 generator crashed** (`x[:, 2:] = x[:, :-3]` shape bug),
   which is why `results/express_formal/done/` has no cycle3 rows. NOTE: the obvious one-liner
   fix (`x[:, 3:] = x[:, :-3]`) is itself semantically wrong -- a single shifted copy produces
   non-periodic sequences (verified: symbol agreement ~0.52 = chance). The shipped fix builds
   true period-3 strings by tiling the first three symbols; both generators now verified to
   emit fully period-3 positives. The PV variant scheduled by run_all.py was unaffected by the
   crash but had its own task-definition fix (item 5).
5. **PV `cycle3` was a different task than the paper's** (sum%3 membership). Re-aligned to the
   paper definition (period-3 membership); PV `dyck2` negatives were uniform random strings
   (trivially separable at 0.9+ accuracy after 20 steps -- verified). Negatives are now
   shuffled valid words (same symbol multiset, broken nesting).
   -> Table IV formal-battery numbers inherit these task definitions as originally run.
6. **MQAR Table I honest regressions**: at D=256 (regimes C and L) and S10/D64/A, cyclic is
   far below pair (e.g. 0.083 vs 0.972 at S8/D256/L). These are faithfully reported in
   RESULTS.md; the wiring is not a universal free lunch at small width/undertrained budgets.
7. **Reproducibility gaps closed**: `multitask_mqar/run.py` and `plots.py` were reconstructed
   (marked with provenance headers; fresh runs are format-identical, not bit-identical);
   `run_all.py` takes `--data_root/--text_path` and skips missing-data jobs loudly;
   `shakespeare.txt` and the AG News/CIFAR-10 npy data remain un-shipped (external data).
8. Minor hygiene: MFU now uses the actual GPU peak (RTX A4000 = 153 TFLOPS; old logs said
   "mfu_a100" but the value was divided by 312), `--bias/--save_ckpt` are now real toggles,
   `get_lr` boundary fixed, ListOps no longer truncates overlong expressions (regenerates),
   meta.json can no longer contain nulls, RoPE cache rebuilds for long T, `__pycache__`
   artifacts untracked, MIT LICENSE added (nanoGPT-derived files credit Karpathy's MIT code).

## Citation

If you use this implementation or build upon the proposed method, please cite:

```bibtex
@misc{sidharth2026yourqueryismykey,
  author        = {Sidharth S. S.},
  title         = {Your Query is My Key: Halving Attention
                   Parameters via Cross-Head Cyclic Rings},
  year          = {2026},
  eprint        = {2611.38680},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.38680}
}
```

## Replication of the Section VII Experiments

The folder [`Your_Query_is_My_Key/`](Your_Query_is_My_Key/) contains the code and committed per-run results for every experiment in the paper
(see [Known issues & honest caveats](#known-issues--honest-caveats-post-review) below before citing specific numbers):

- MQAR grid
- Grokking figure
- Character-level language modelling (charLM)
- Memory microbenchmarks
- Expressiveness battery
- Multitask AG-News / CIFAR-10

Experiments were conducted on **2× RTX A4000**, using three experimental arms:

- Pair
- Cyclic
- FastCyclic

Each experiment uses seeds `{0, 1, 2}`, with FastCyclicAttention added as a third experimental arm.
