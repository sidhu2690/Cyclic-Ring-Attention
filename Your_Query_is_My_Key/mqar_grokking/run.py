"""Fig. 3 (MQAR grokking-style transition) -- one seed, all arms.

Scaled-down reference run exactly as captioned: S=4, V=64, D=64, H=4, batch 64,
lr 7e-4, 2500 steps.  Accuracy on fresh sequences is evaluated densely so the
crossing step (first time eval accuracy exceeds 0.9) can be reported.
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
from tasks import MQARConfig, MQARTask
from exp_utils import save_curves


@torch.no_grad()
def exact_acc(tr, batches):
    hit = tot = 0
    for x, y in batches:
        logits, _ = tr.model(x.to(tr.device), y.to(tr.device))
        pred = logits[:, -1, :].argmax(-1).cpu()
        hit += int((pred == y).sum())
        tot += len(y)
    return hit / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="pair", choices=["pair", "cyclic", "fastcyclic"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mqar_grokking"))
    a = ap.parse_args()

    tag = f"S4_V64_D64_H4_{a.arm}_seed{a.seed}"
    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    cfg = MQARConfig(n_pairs=4, d_model=64, n_heads=4, vocab=64, batch=64,
                     steps=a.steps, lr=7e-4)
    task = MQARTask(cfg)
    device = torch.device(a.device)
    seed_everything(a.seed)
    model = build_model(vocab=64, attention=a.arm, d_model=64, n_heads=4, head_dim=16,
                        ff=32, seq_len=cfg.seq_len, n_layers=2)
    tr = Trainer(model, lr=7e-4, device=device)
    eval_fixed = task.eval_batches(512, seed=123 + a.seed)

    steps_l, acc_l, loss_l, loss_steps_l = [], [], [], []
    crossing = None
    t0 = time.time()
    for step in range(a.steps):
        x, y = task.batch(cfg.batch)
        loss = tr.step(x, y)
        if step % 10 == 0:
            loss_steps_l.append(step)
            loss_l.append(float(loss))
        acc = exact_acc(tr, eval_fixed)
        steps_l.append(step + 1)
        acc_l.append(acc)
        if crossing is None and acc > 0.9:
            crossing = step + 1

    res = {"tag": tag, "arm": a.arm, "seed": a.seed, "crossing_step": crossing,
           "final_acc": acc_l[-1], "loss_last": float(loss), "seconds": round(time.time() - t0, 1)}
    with open(marker, "w") as f:
        json.dump(res, f, indent=1)
    save_curves(os.path.join(a.out_dir, "curves", tag + ".npz"),
                step=np.array(steps_l), acc=np.array(acc_l),
                loss_step=np.array(loss_steps_l), loss=np.array(loss_l))
    print("DONE", tag, "crossing", crossing, "final", round(acc_l[-1], 4), flush=True)


if __name__ == "__main__":
    main()
