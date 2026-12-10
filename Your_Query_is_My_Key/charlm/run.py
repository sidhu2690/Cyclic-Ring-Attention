"""Table II (char-level LM) -- one (row, corpus, seed) run.

Rows (D/H/ff) follow the paper's parameter table exactly:
  16pair  D256 H16 ff512 pair       1,385,472 params
  16cyc   D256 H16 ff512 cyclic     1,254,400
  16cyc600 D256 H16 ff600 cyclic    1,389,568
  32pair  D512 H32 ff1024 pair      5,392,384
  32cyc   D512 H32 ff1024 cyclic    4,868,096
  (+ fastcyclic twins of the two cyclic rows)

Protocol: 2 layers, T=64, batch 32, 2500 steps (~5.12M tokens), Adam lr 3e-4,
head_dim 16, untied output head.  Corpus: 'real' (top-146 chars of a text file,
276 KB) or 'synthetic' (the shipped code's deterministic 146-symbol Markov
fallback -- its CE cannot reproduce the tex value, reported separately).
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
from tasks import CharLMTask
from exp_utils import save_curves

ROWS = {           # name -> (arm, D, H, ff)
    "16pair":   ("pair", 256, 16, 512),
    "16cyc":    ("cyclic", 256, 16, 512),
    "16cyc600": ("cyclic", 256, 16, 600),
    "16fast":   ("fastcyclic", 256, 16, 512),
    "32pair":   ("pair", 512, 32, 1024),
    "32cyc":    ("cyclic", 512, 32, 1024),
    "32fast":   ("fastcyclic", 512, 32, 1024),
}


@torch.no_grad()
def val_ce(tr, batches):
    tot = 0.0
    for x, y in batches:
        _, loss = tr.model(x.to(tr.device), y.to(tr.device))
        tot += float(loss)
    return tot / len(batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True, choices=sorted(ROWS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--corpus", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--text_path", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "charlm"))
    a = ap.parse_args()

    tag = f"{a.row}_{a.corpus}_seed{a.seed}"
    done_dir = os.path.join(a.out_dir, "done")
    os.makedirs(done_dir, exist_ok=True)
    marker = os.path.join(done_dir, tag + ".json")
    if os.path.exists(marker):
        print("[skip]", tag)
        return

    arm, D, H, ff = ROWS[a.row]
    if a.corpus == "real":
        tp = (a.text_path or "").strip()
        if not tp or not os.path.exists(tp):
            raise SystemExit("--corpus real requires --text_path pointing to an existing "
                             "text file (the repo does not ship the corpus; audit L6)")
    task = CharLMTask(text_path=a.text_path if a.corpus == "real" else "")
    device = torch.device(a.device)
    seed_everything(a.seed)
    model = build_model(vocab=task.vocab_size, attention=arm, d_model=D, n_heads=H,
                        head_dim=16, ff=ff, seq_len=64, n_layers=2)
    tr = Trainer(model, lr=a.lr, device=device)

    g = torch.Generator().manual_seed(50_000 + a.seed)
    loss_steps, loss_vals, ce_steps, ce_vals = [], [], [], []
    t0 = time.time()
    for step in range(a.steps):
        x, y = task.sample_batch(32, g)
        loss = tr.step(x, y)
        if step % 25 == 0 or step == a.steps - 1:
            loss_steps.append(step)
            loss_vals.append(float(loss))
        if (step + 1) % 250 == 0 or step == 0:
            ce_steps.append(step + 1)
            ce_vals.append(val_ce(tr, task.eval_batches(16, n_batches=8)))

    ce = val_ce(tr, task.eval_batches(32, n_batches=50))
    res = {"row": a.row, "arm": arm, "D": D, "H": H, "ff": ff, "seed": a.seed,
           "corpus": a.corpus, "text_path": a.text_path, "val_ce": ce,
           "ppl": float(np.exp(ce)), "loss_last": float(loss),
           "total_params": sum(p.numel() for p in model.parameters()),
           "qk_params": model.qk_parameters(),
           "vocab": task.vocab_size, "synthetic": task.is_synthetic,
           "seconds": round(time.time() - t0, 1)}
    with open(marker, "w") as f:
        json.dump(res, f, indent=1)
    save_curves(os.path.join(a.out_dir, "curves", tag + ".npz"),
                loss_step=np.array(loss_steps), loss=np.array(loss_vals),
                ce_step=np.array(ce_steps), ce=np.array(ce_vals))
    print("DONE", tag, "val_ce", round(ce, 4), "params", res["total_params"], flush=True)


if __name__ == "__main__":
    main()
