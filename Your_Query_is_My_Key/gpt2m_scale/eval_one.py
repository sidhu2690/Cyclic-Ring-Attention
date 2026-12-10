"""Full-pass test-set evaluation of ONE arm's checkpoint (usage: python eval_one.py <arm>).
Evaluates on the ENTIRE Minipile test split -- deterministic. Run two instances with
CUDA_VISIBLE_DEVICES=0/1 to parallelize arms across GPUs.

Checkpoint expectations:
  - NEW checkpoints (post-fix trainers): fastcyclic gate was folded into the raw
    weights at save time (W <- W0 + gamma*(W-W0)), so plain loading evaluates
    exactly the trained function.
  - OLD checkpoints (pre-fix): fastcyclic anchors (w0) are absent; the model loads
    with gamma=1 and evaluates raw weights -- identical to how the original numbers
    were produced.
"""
import json
import math
import os
import sys

import numpy as np
import torch

from model_cyclic import GPT, GPTConfig

arm = sys.argv[1]
BLOCK = 1024
BATCH = 6
device = "cuda:0"

data = np.memmap("data_minipile/test.bin", dtype=np.uint16, mode="r")
n_windows = len(data) // BLOCK
print(f"[{arm}] test tokens: {len(data):,} -> {n_windows:,} full windows", flush=True)

ck = torch.load(f"runs_mp/{arm}/ckpt.pt", map_location="cpu")
cfg_kwargs = {k: v for k, v in ck["config"].items() if k in GPTConfig.__dataclass_fields__}
model = GPT(GPTConfig(**cfg_kwargs))
missing, unexpected = model.load_state_dict(ck["model"], strict=False)
if unexpected:
    raise RuntimeError(f"unexpected keys in ckpt: {unexpected}")
if missing and not all(k.endswith("w0") for k in missing):
    raise RuntimeError(f"unexpected missing keys: {missing}")
if missing:
    print(f"[{arm}] note: {len(missing)} legacy keys absent (pre-fix checkpoint); "
          "evaluating at gamma=1 as originally produced", flush=True)
model.to(device).eval()
folded = ck.get("folded_modules", [])
if folded:
    print(f"[{arm}] checkpoint has folded fastcyclic weights: {len(folded)} modules", flush=True)

total_nll, total_cnt = 0.0, 0
with torch.no_grad():
    for i in range(0, n_windows, BATCH):
        w = min(BATCH, n_windows - i)
        x = torch.from_numpy(np.stack([data[(i + j) * BLOCK:(i + j) * BLOCK + BLOCK] for j in range(w)]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[(i + j) * BLOCK + 1:(i + j) * BLOCK + 1 + BLOCK] for j in range(w)]).astype(np.int64))
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # pass targets so the forward returns FULL (B,T,V) logits (with
            # targets=None it would return LAST-position (B,1,V) logits); the
            # returned loss is discarded -- NLL is recomputed from the logits
            logits, _ = model(x, y)
        nll = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), y.view(-1), reduction="sum")
        total_nll += float(nll)
        total_cnt += y.numel()
        del logits, nll
        if i % (BATCH * 200) == 0:
            print(f"[{arm}] {i + w}/{n_windows} windows  running bpc {(total_nll/total_cnt)/math.log(2):.5f}", flush=True)

bpc = (total_nll / total_cnt) / math.log(2)
ppl = math.exp(total_nll / total_cnt)
res = {"arm": arm, "test_bpc_per_token": round(bpc, 5), "test_ppl": round(ppl, 3),
       "tokens_scored": total_cnt, "params_total": sum(p.numel() for p in model.parameters()),
       "ckpt_step": ck.get("step"), "folded": bool(folded)}
with open(f"eval_{arm}.json", "w") as f:
    json.dump(res, f, indent=2)
print(f"[{arm}] DONE: {res}", flush=True)
