"""Table V part 1 (multitask MQAR, V=8192): one (width, seed) -> all three arms.

PROVENANCE: reconstructed post-hoc (Dec 2026). The original multitask_mqar/run.py
ran on the author's machine and was never committed, but its 9 result JSONs are
committed under results/multitask_mqar/done/. This file re-implements the runner
to match the committed JSON schema and the sibling experiments' conventions
(build_model + MQARTask from common/, 2 layers, b128, lr 7e-4, 3000 steps).
Fresh runs with this file produce numbers in the same format; they are NOT
bit-identical to the committed results (RNG order of the original file is unknown).

Protocol: V=8192 keys/values (chance 1/8192), S=8 pairs, widths 64/4, 128/8,
256/16 (D/H), batch 128, Adam lr 7e-4, 3000 steps; final exact-match accuracy on
4096 held-out samples per arm.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch

from core import build_model, seed_everything, Trainer
from tasks import MQARConfig, MQARTask

ARMS = ("pair", "cyclic", "fastcyclic")


def exact_acc(tr, batches):
    hit = tot = 0
    with torch.no_grad():
        for x, y in batches:
            logits, _ = tr.model(x.to(tr.device), y.to(tr.device))
            pred = logits[:, -1, :].argmax(-1).cpu()
            hit += int((pred == y).sum())
            tot += len(y)
    return hit / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", required=True, help="D/H, e.g. 128/8")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "results", "multitask_mqar"))
    a = ap.parse_args()

    D, H = (int(x) for x in a.width.split("/"))
    tag = f"V8192_S8_{D}_{H}_seed{a.seed}"
    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    device = torch.device(a.device)
    chance = 1.0 / 8192
    out = {"vocab": 8192, "S": 8, "width": a.width, "D": D, "H": H, "seed": a.seed,
           "steps": a.steps, "chance": chance, "arms": {}, "seconds": 0.0}
    t0 = time.time()
    for arm in ARMS:
        seed_everything(a.seed)
        cfg = MQARConfig(n_pairs=8, d_model=D, n_heads=H, vocab=8192,
                         batch=a.batch, steps=a.steps, lr=a.lr)
        task = MQARTask(cfg)
        eval_final = task.eval_batches(4096, seed=4242 + a.seed)
        model = build_model(vocab=cfg.vocab, attention=arm, d_model=cfg.d_model,
                            n_heads=cfg.n_heads, head_dim=cfg.head_dim, ff=cfg.ff_hidden,
                            seq_len=cfg.seq_len, n_layers=2)
        tr = Trainer(model, lr=a.lr, device=device)
        loss_last = 0.0
        for step in range(a.steps):
            x, y = task.batch(cfg.batch)
            loss_last = tr.step(x, y)
        acc = exact_acc(tr, eval_final)
        out["arms"][arm] = {"exact_acc": round(acc, 6), "loss_last": round(loss_last, 6)}
        print(f"[{tag}] {arm}: exact_acc {acc:.4f} (chance {chance:.6f})", flush=True)
    out["seconds"] = round(time.time() - t0, 1)

    with open(marker, "w") as f:
        json.dump(out, f, indent=2)
    print("[done]", tag, flush=True)


if __name__ == "__main__":
    main()
