"""Definitive full-pass test evaluation of each finished checkpoint (3 arms)
on the ENTIRE Minipile test split (16,538,604 tokens -- 250x bigger than the
training-time val estimate, so the noise that made best-val comparisons fuzzy
collapses here). Non-overlapping 1024-token windows, bf16 forward, all positions scored.
"""
import json
import math
import os
import sys

import numpy as np
import torch

from model_cyclic import GPT, GPTConfig

ARMS = ["pair", "cyclic", "fastcyclic"]
BLOCK = 1024
BATCH = 6
device = "cuda:0"

import json as _json
DONE = {}
if os.path.exists("eval_testset.json"):
    DONE = _json.load(open("eval_testset.json"))
    print("already done, skipping:", [a for a in ARMS if a in DONE], flush=True)

data = np.memmap("data_minipile/test.bin", dtype=np.uint16, mode="r")
n_windows = len(data) // BLOCK
print(f"test tokens: {len(data):,} -> {n_windows:,} full windows", flush=True)

results = dict(DONE)
for arm in ARMS:
    if arm in DONE:
        continue
    ck = torch.load(f"runs_mp/{arm}/ckpt.pt", map_location="cpu")
    cfg_kwargs = {k: v for k, v in ck["config"].items() if k in GPTConfig.__dataclass_fields__}
    cfg = GPTConfig(**cfg_kwargs)
    model = GPT(cfg)
    # strict=False: old fastcyclic ckpts predate the persistent w0 buffer
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in ckpt: {unexpected}")
    if missing and not all(k.endswith("w0") for k in missing):
        raise RuntimeError(f"unexpected missing keys: {missing}")
    if missing:
        print(f"[{arm}] note: {len(missing)} legacy keys absent (pre-fix checkpoint, w0); "
              "gate evaluates at gamma=1 exactly as when these numbers were produced", flush=True)
    model.to(device).eval()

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
    bpc = (total_nll / total_cnt) / math.log(2)
    ppl = math.exp(total_nll / total_cnt)
    results[arm] = {"test_bpc_per_token": round(bpc, 5), "test_ppl": round(ppl, 3),
                    "tokens_scored": total_cnt, "params_total": sum(p.numel() for p in model.parameters())}
    print(f"{arm:11s} TEST bpc/token {bpc:.5f} | ppl {ppl:,.1f} | {total_cnt:,} tokens scored", flush=True)
    del model
    torch.cuda.empty_cache()

with open("eval_testset.json", "w") as f:
    json.dump(results, f, indent=2)
print("\n=== FINAL TEST-SET RANKING ===", flush=True)
for arm, r in sorted(results.items(), key=lambda kv: kv[1]["test_bpc_per_token"]):
    print(f"  {arm:11s} {r['test_bpc_per_token']:.5f} bpc/token   (ppl {r['test_ppl']:,.1f})", flush=True)
