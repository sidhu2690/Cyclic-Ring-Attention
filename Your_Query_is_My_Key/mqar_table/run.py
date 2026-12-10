"""Table I (MQAR) -- one (cell, regime, arm, seed) run.

Paper protocol: vocab 256, chance 1/256, ff = D/2, seq = 2S+1, keys sampled
without replacement, Adam, batch 128.  Regimes:
  C: lr 7e-4, 8000 steps (stated in the tex for every cell)
  A: lr 2e-3, 4000 steps (the (S10,D64,H4) cell in the tex)
  L: lr 7e-4, 30000 steps (the paper's own long probes; needed for D>=256
     where BOTH arms under-train at 8k steps -- reported alongside C)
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
    ap.add_argument("--S", type=int, required=True)
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--regime", default="C")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="pair", choices=["pair", "cyclic", "fastcyclic"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mqar_table"))
    a = ap.parse_args()

    cfg = MQARConfig(n_pairs=a.S, d_model=a.D, n_heads=a.H, steps=a.steps, lr=a.lr, regime=a.regime)
    task = MQARTask(cfg)
    tag = f"S{a.S}_D{a.D}_H{a.H}_{a.regime}_{a.arm}_seed{a.seed}"
    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    device = torch.device(a.device)
    seed_everything(a.seed)
    eval_final = task.eval_batches(4096, seed=4242 + a.seed)
    model = build_model(vocab=cfg.vocab, attention=a.arm, d_model=cfg.d_model,
                        n_heads=cfg.n_heads, head_dim=cfg.head_dim, ff=cfg.ff_hidden,
                        seq_len=cfg.seq_len, n_layers=2)
    tr = Trainer(model, lr=a.lr, device=device)

    loss_steps, loss_vals, acc_steps, acc_vals = [], [], [], []
    acc_train_steps, acc_train_vals = [], []  # in-sample series (audit M4: separate from held-out)
    train_batches = 0
    t0 = time.time()
    for step in range(a.steps):
        x, y = task.batch(cfg.batch)
        loss = tr.step(x, y)
        train_batches += 1
        if step % 25 == 0 or step == a.steps - 1:
            loss_steps.append(step)
            loss_vals.append(float(loss))
        if (step + 1) % 250 == 0 or step == 0:
            # in-sample accuracy on the CURRENT training batch (audit M4: previously
            # overwritten every 1000 steps by held-out accuracy, mixing two semantics
            # in one series)
            acc_train_steps.append(step + 1)
            acc_train_vals.append(exact_acc(tr, [(x, y)]))
        if (step + 1) % 1000 == 0:
            acc_steps.append(step + 1)
            acc_vals.append(exact_acc(tr, task.eval_batches(1024, seed=90_000 + step)))

    acc = exact_acc(tr, eval_final)
    secs = round(time.time() - t0, 1)
    res = {"S": a.S, "D": a.D, "H": a.H, "regime": a.regime, "steps": a.steps,
           "lr": a.lr, "seed": a.seed, "arm": a.arm, "exact_acc": acc,
           "loss_last": float(loss), "seconds": secs,
           "vocab": cfg.vocab, "chance": cfg.chance, "ff": cfg.ff_hidden,
           "qk_params": model.qk_parameters()}
    with open(marker, "w") as f:
        json.dump(res, f, indent=1)
    save_curves(os.path.join(a.out_dir, "curves", tag + ".npz"),
                loss_step=np.array(loss_steps), loss=np.array(loss_vals),
                acc_step=np.array(acc_steps), acc=np.array(acc_vals),
                acc_train_step=np.array(acc_train_steps), acc_train=np.array(acc_train_vals))
    print("DONE", tag, "acc", round(acc, 4), f"{secs}s", flush=True)


if __name__ == "__main__":
    main()
