"""Table IV part 1 (in-distribution formal battery) -- one (task, H, seed), all arms.

Paper protocol: first/parity/cycle3/dyck2 at T=64, vocab 16, chance 0.5;
2-layer models, ff = D, head_dim 16, num_classes 2, Adam lr 1e-3, batch 128,
2000 steps; balanced eval on 2048 held-out examples (their generator seeds).
fastcyclic added as a third arm.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import numpy as np
import torch

from core import build_model, seed_everything, Trainer
from tasks import FormalTaskGeneratorPV as FormalTaskGenerator
from exp_utils import save_curves

ARMS = ("pair", "cyclic", "fastcyclic")


@torch.no_grad()
def evaluate(tr, batches):
    hit = tot = 0
    for x, y in batches:
        logits, _ = tr.model(x.to(tr.device), y.to(tr.device))
        pred = logits[:, -1, :].argmax(-1).cpu()   # classification head trains on the last position
        hit += int((pred == y).sum())
        tot += len(y)
    return hit / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["first", "parity", "cycle3", "dyck2"])
    ap.add_argument("--H", type=int, required=True, choices=[4, 8, 16, 32])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "express_formal_pv"))
    a = ap.parse_args()

    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    tag = f"pv_{a.task}_H{a.H}_seed{a.seed}"
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    gen = FormalTaskGenerator(a.task, seq_len=64, vocab=16)
    D = 16 * a.H
    device = torch.device(a.device)
    out = {"task": a.task, "H": a.H, "D": D, "seed": a.seed, "steps": a.steps,
           "chance": 0.5, "arms": {}}
    t0 = time.time()
    for arm in ARMS:
        seed_everything(a.seed)
        eval_set = gen.balanced_eval_batches(n_total=2048, seed=777 + a.seed)
        model = build_model(vocab=16, attention=arm, d_model=D, n_heads=a.H, head_dim=16,
                            ff=D, seq_len=64, n_layers=2, num_classes=2)
        tr = Trainer(model, lr=1e-3, device=device)
        curve_s, curve_v = [], []
        for step in range(a.steps):
            x, y = gen.sample_batch(128, seed=a.seed * 100_000 + step)
            loss = tr.step(x, y)
            if (step + 1) % 200 == 0 or step == 0:
                curve_s.append(step + 1)
                curve_v.append(evaluate(tr, eval_set[:2]))
        acc = evaluate(tr, eval_set)
        out["arms"][arm] = {"acc": acc, "loss_last": float(loss)}
        save_curves(os.path.join(a.out_dir, "curves", f"{tag}_{arm}.npz"),
                    step=np.array(curve_s), eval_acc=np.array(curve_v))
    out["seconds"] = round(time.time() - t0, 1)
    with open(marker, "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", tag, {k: round(v["acc"], 3) for k, v in out["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
