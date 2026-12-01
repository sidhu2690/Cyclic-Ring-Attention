"""Table IV part 3 (length generalisation) -- one (task, H, seed), all arms.

Protocol: train at T=32, evaluate at T in {32, 64, 128} (in-distribution 32 is
the training length; 64/128 are pure length extrapolation).  2000 steps,
lr 1e-3, batch 128, 2 layers, ff = D, head_dim 16.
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
TEST_LENGTHS = (32, 64, 128)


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
    ap.add_argument("--task", required=True, choices=["first", "dyck2"])
    ap.add_argument("--train_L", type=int, default=32, choices=[32, 64])
    ap.add_argument("--H", type=int, required=True, choices=[4, 8, 16, 32])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "express_lengthgen_pv"))
    a = ap.parse_args()

    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    tag = f"pvl_{a.task}_tr{a.train_L}_H{a.H}_seed{a.seed}"
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    D = 16 * a.H
    device = torch.device(a.device)
    out = {"task": a.task, "H": a.H, "D": D, "seed": a.seed, "steps": a.steps,
           "train_T": a.train_L, "test_lengths": list(TEST_LENGTHS), "arms": {}}
    t0 = time.time()
    for arm in ARMS:
        seed_everything(a.seed)
        model = build_model(vocab=16, attention=arm, d_model=D, n_heads=a.H, head_dim=16,
                            ff=D, seq_len=128, n_layers=2, num_classes=2)
        tr = Trainer(model, lr=1e-3, device=device)
        gen_train = FormalTaskGenerator(a.task, seq_len=a.train_L, vocab=16)
        for step in range(a.steps):
            x, y = gen_train.sample_batch(128, seed=a.seed * 100_000 + step)
            tr.step(x, y)
        accs = {}
        for T in TEST_LENGTHS:
            gen_t = FormalTaskGenerator(a.task, seq_len=T, vocab=16)
            accs[str(T)] = evaluate(tr, gen_t.balanced_eval_batches(n_total=1024, seed=909 + a.seed))
        out["arms"][arm] = {"acc_by_T": accs}
        save_curves(os.path.join(a.out_dir, "curves", f"{tag}_{arm}.npz"),
                    lengths=np.array(TEST_LENGTHS),
                    acc=np.array([accs[str(T)] for T in TEST_LENGTHS]))
    out["seconds"] = round(time.time() - t0, 1)
    with open(marker, "w") as f:
        json.dump(out, f, indent=1)
    print("DONE", tag, {k: {t: round(x, 3) for t, x in v["acc_by_T"].items()} for k, v in out["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
