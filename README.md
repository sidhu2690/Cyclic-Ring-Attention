# Your Query Is My Key: From-Scratch Reproduction

Clean reproduction of the experiments in `arXiv:2611.38680v2`.

The repository includes the source, tests, experiment logs, and compact result
files. Datasets, caches, and model checkpoints are intentionally excluded.

- `attention.py`: pair/normal, cyclic, and FastCycle attention.
- `model.py`: small RMSNorm + SwiGLU models used by the paper's task suite.
- `model_gpt.py`: exact GPT-2 Medium-sized training model.
- `data.py`: deterministic task generators and split MiniPile token storage.
- `main.py`: command-line entry point.
- `thermal.py`: optional 90-minute work / 10-minute cooldown runner.

## Environment

Use a Python environment with PyTorch and CUDA. Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

Validate the checkout:

```bash
python -m pytest -q
python main.py smoke --device cuda:0 --output-dir results/smoke
```

Run the full two-GPU reproduction:

```bash
./scripts/run_reproduction_sharded.sh
```

The runner assigns disjoint shards to GPU 0 and GPU 1, writes to
`results/reproduction_v1`, and builds the final audit at
`results/reproduction_v1/summary.json`. It resumes from completed per-run JSON
files. The unsharded `scripts/run_reproduction.sh` remains available as a
single-order fallback. The paper's small-model experiments run in FP32. The
GPT-355M reference runs use mixed-precision training.

## Paper Experiments

```bash
python main.py theory --output-dir results
python main.py memory --device cuda:0 --output-dir results
python main.py char-lm --device cuda:0 --output-dir results
python main.py mqar --device cuda:0 --output-dir results
python main.py mqar-phase --device cuda:0 --output-dir results
python main.py mqar-multitask --device cuda:0 --output-dir results
python main.py formal --device cuda:0 --output-dir results
python main.py length --device cuda:0 --output-dir results
python main.py ag-news --device cuda:0 --output-dir results
python main.py cifar10 --device cuda:0 --output-dir results
```

For parallel execution, add `--shard-index` and `--shard-count` to the task
commands. Each shard writes the same per-run filenames, so completed runs are
shared and resumed safely.

The small experiments use a 2-layer RMSNorm/SwiGLU model with split-half RoPE,
except the length-generalisation probe, which intentionally uses no positional
encoding. The MQAR table, phase-transition probe, formal-language battery,
ListOps, length sweep, AG News, CIFAR-10, and multitask suite each cover the
pair, cyclic, and FastCycle arms.

## MiniPile GPT-355M

Prepare GPT-2 tokenized train/validation/test splits:

```bash
python main.py prepare-minipile --token-path cache/minipile
```

Train the normal and cyclic arms:

```bash
./scripts/run_gpt_minipile.sh
```

The script trains pair on GPU 0 and cyclic on GPU 1 in parallel. Override
`TOKEN_PATH`, `RESULT_ROOT`, or `TEMPERATURE_THRESHOLD` in the environment when
needed. The reproduction scripts default to a 97°C emergency stop threshold.

`thermal.py` defaults to 5400 seconds of work followed by 600 seconds of idle
time, pins the child process to `--gpu-index`, and pauses early if the selected
GPU exceeds the temperature threshold. Keep this optional runner outside the
core library so ordinary users do not need the duty cycle.
GPT training checkpoints are resumable. The repository result tree also
contains the completed reference pair/cyclic run summaries and full-test
metrics under `results/reference_gpt/`.

## Audit

```bash
python report.py \
  --results-dir results/reproduction_v1 \
  --output results/reproduction_v1/summary.json
```

The report discovers completed per-run JSON files even while a sweep is still
running. It gives per-suite run counts, means, sample standard deviations, and
the GPT best/final validation plus test metrics. It is descriptive: the goal is
correct reproduction and inspection, not matching every table number exactly.
