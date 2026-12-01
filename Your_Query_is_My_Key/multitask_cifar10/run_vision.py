"""Table V (multitask protocol) CIFAR-10 -- one (arm, seed, layers).

Faithful re-implementation of the shipped train_vision.py loop: 32x32 images
split into an 8x8 grid of 4x4-pixel patches (Linear(16*channels, 128)), cls
token appended at the END (sequence length 65), learned positions, D=128, H=4,
SwiGLU 3D, RMSNorm, classify from the cls position; AdamW lr 4e-4 betas
(.9, .95) wd .01, warmup-50 + cosine-to-10% schedule, bf16 autocast, clip 1.0,
batch 64, monitor eval on up to 1024 examples every 150 steps, full final test
eval.  Arms: pair (cyclic draw with wk re-drawn: randn*.02, seed
90000019+seed*1009+i), cyclic, fastcyclic.  The tex protocol says 2 layers,
the shipped code 4 -- both runnable.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "multitask", "lib"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gpt_reference import RMSNorm, SwiGLUFFN
from plain_cyclic import PlainCyclicSelfAttention
from fastcyclic_mt import FastCyclicSelfAttentionMT

D, H, L = 128, 4, 65


class Pair(nn.Module):
    def __init__(self, d, h, max_len):
        super().__init__()
        self.h = h
        dh = d // h
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        inv = 10000.0 ** (-2 * torch.arange(dh // 2, dtype=torch.float32) / dh)
        f = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        self.register_buffer("c", f.cos().view(1, max_len, 1, -1), persistent=False)
        self.register_buffer("s", f.sin().view(1, max_len, 1, -1), persistent=False)

    def forward(self, x):
        from fused6 import apply_rope_single
        B, T, _ = x.shape
        c, s = self.c[:, :T].to(x.dtype), self.s[:, :T].to(x.dtype)
        q = apply_rope_single(self.wq(x).view(B, T, self.h, -1), c, s).transpose(1, 2)
        k = apply_rope_single(self.wk(x).view(B, T, self.h, -1), c, s).transpose(1, 2)
        v = self.wv(x).view(B, T, self.h, -1).transpose(1, 2)
        return self.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True)
                       .transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, arm, d, h, max_len):
        super().__init__()
        self.n1 = RMSNorm(d)
        if arm == "pair":
            self.attn = Pair(d, h, max_len)
        elif arm == "cyclic":
            self.attn = PlainCyclicSelfAttention(d, h, max_len=max_len)
        else:
            self.attn = FastCyclicSelfAttentionMT(d, h, max_len=max_len)
        self.n2 = RMSNorm(d)
        self.ff = SwiGLUFFN(d, 3 * d)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class Model(nn.Module):
    def __init__(self, arm, layers, channels):
        super().__init__()
        self.patch = nn.Linear(16 * channels, D, bias=False)
        self.position = nn.Parameter(torch.randn(1, L, D) * .02)
        self.cls = nn.Parameter(torch.randn(1, 1, D) * .02)
        self.blocks = nn.ModuleList([Block(arm, D, H, L) for _ in range(layers)])
        self.norm = RMSNorm(D)
        self.head = nn.Linear(D, 10, bias=False)
        self.apply(self.init)

    @staticmethod
    def init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0., std=.02)

    def forward(self, x):
        B = x.shape[0]
        x = x.reshape(B, 8, 4, 8, 4, x.shape[-1]).permute(0, 1, 3, 2, 4, 5).reshape(B, 64, 16 * x.shape[-1])
        x = self.patch(x)
        x = torch.cat([x, self.cls.expand(B, -1, -1)], 1) + self.position
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x)[:, -1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["pair", "cyclic", "fastcyclic"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--interval", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--task", default="cifar10")
    ap.add_argument("--data_root", required=True, help="dir containing <task>/{manifest.json,*.npy}")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=os.path.join(HERE, "..", "results", "multitask_cifar10"))
    a = ap.parse_args()

    tag = f"{a.task}_{a.arm}_L{a.layers}_seed{a.seed}"
    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    root = Path(a.data_root) / a.task
    manifest = json.load(open(root / "manifest.json"))
    dev = torch.device(a.device)
    channels = 3 if a.task == "cifar10" else 1
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    if a.arm == "pair":
        m = Model("cyclic", a.layers, channels)
        for i, b in enumerate(m.blocks):
            old = b.attn
            new = Pair(D, H, L)
            g = torch.Generator().manual_seed(90000019 + a.seed * 1009 + i)
            with torch.no_grad():
                new.wq.weight.copy_(old.w_qk.weight)
                new.wk.weight.copy_(torch.randn(new.wk.weight.shape, generator=g) * .02)
                new.wv.weight.copy_(old.w_v.weight)
                new.wo.weight.copy_(old.w_o.weight)
            b.attn = new
    else:
        m = Model(a.arm, a.layers, channels)
    m = m.to(dev)

    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(.9, .95), weight_decay=.01)
    rng = torch.Generator().manual_seed(100031 + a.seed)
    sets = {s: {k: np.load(root / f"{s}_{k}.npy", mmap_mode="r") for k in ("x", "y")}
            for s in ("train", "monitor", "final")}

    def get(split, ids):
        x = torch.from_numpy(np.asarray(sets[split]["x"][ids], dtype=np.float32)).to(dev) / 127.5 - 1.
        y = torch.from_numpy(np.asarray(sets[split]["y"][ids], dtype=np.int64)).to(dev)
        return x, y

    @torch.no_grad()
    def evaluate(split, final=False):
        m.eval()
        n = len(sets[split]["y"])
        n = n if final else min(n, 1024)
        correct = 0
        loss = 0.0
        for j in range(0, n, 64):
            x, y = get(split, np.arange(j, min(j + 64, n)))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = m(x)
                lb = F.cross_entropy(z, y, reduction="sum")
            correct += int((z.argmax(-1) == y).sum())
            loss += float(lb)
        m.train()
        return {"accuracy": correct / n, "loss": loss / n, "count": n}

    qk = a.layers * D * D * (2 if a.arm == "pair" else 1)
    res = {"tag": tag, "arm": a.arm, "layers": a.layers, "seed": a.seed, "steps": a.steps,
           "task": a.task, "manifest": manifest, "qk_parameters": qk,
           "total_parameters": sum(p.numel() for p in m.parameters()), "records": []}
    rec_steps, rec_acc, rec_loss = [], [], []
    n_train = len(sets["train"]["y"])
    start = time.time()
    train_sec = 0.0
    m.train()
    loss = None
    for step in range(a.steps + 1):
        if step:
            tm = time.time()
            fac = min(1., step / 50.) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / a.steps)))
            opt.param_groups[0]["lr"] = 4e-4 * fac
            opt.zero_grad(set_to_none=True)
            ids = torch.randint(0, n_train, (a.batch,), generator=rng).numpy()
            x, y = get("train", ids)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = m(x)
                loss = F.cross_entropy(z, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            train_sec += time.time() - tm
        if step % a.interval == 0 or step == a.steps:
            r = {"step": step, "train_loss": float(loss) if step else None,
                 "validation": evaluate("monitor")}
            res["records"].append(r)
            rec_steps.append(step)
            rec_acc.append(r["validation"]["accuracy"])
            rec_loss.append(r["train_loss"])
            print(tag, step, r["validation"], round(time.time() - start, 1), flush=True)

    res["final_monitor"] = evaluate("monitor", True)
    res["final_test"] = evaluate("final", True)
    res["train_seconds"] = round(train_sec, 1)
    res["wall_seconds"] = round(time.time() - start, 1)
    if dev.type == "cuda":
        res["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    with open(marker, "w") as f:
        json.dump(res, f, indent=1)
    os.makedirs(os.path.join(a.out_dir, "curves"), exist_ok=True)
    np.savez_compressed(os.path.join(a.out_dir, "curves", tag + ".npz"),
                        step=np.array(rec_steps), acc=np.array(rec_acc),
                        train_loss=np.array([x if x is not None else float("nan") for x in rec_loss]))
    print("DONE", tag, "test_acc", round(res["final_test"]["accuracy"], 4), flush=True)


if __name__ == "__main__":
    main()
