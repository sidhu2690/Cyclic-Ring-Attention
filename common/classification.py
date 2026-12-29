"""Shared classification protocol. Each experiment supplies its own model factory and configuration."""

import math
from pathlib import Path
import torch
from torch.nn import functional as F
from main import attention_name
from .data import configuration, Corpus, prepare
from .io import digest
from .training import arguments, evaluate, schedule, setup, train_one


class Classification:
    recall = False

    def __init__(self, model, corpus, cfg, job, device):
        self.model = model.to(device)
        self.data = corpus
        self.cfg = cfg
        self.job = job
        self.device = device
        self.per_epoch = math.ceil(len(corpus.fit) / cfg["batch"])
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )

    def seen(self, steps):
        e, k = divmod(steps, self.per_epoch)
        return e * len(self.data.fit) + k * self.cfg["batch"]

    def batch(self, i):
        ep, k = divmod(i, self.per_epoch)
        bs = self.cfg["batch"]
        ids = self.data.order(self.job["seed"], ep)[k * bs : (k + 1) * bs]
        for g in self.optimizer.param_groups:
            g["lr"] = schedule(i, self.job["steps"], self.cfg["lr"], self.cfg["warmup"])
        return tuple(v.to(self.device) for v in self.data.batch("train", ids))

    def objective(self, x, y):
        return F.cross_entropy(self.model(x), y)

    def eval_due(self, i):
        return (i + 1) % self.per_epoch == 0

    def score(self, split):
        val = split == "validation"
        ids = self.data.val if val else self.data.test

        def batches():
            for k in range(0, len(ids), 64):
                yield tuple(
                    x.to(self.device)
                    for x in self.data.batch(
                        "train" if val else "test", ids[k : k + 64]
                    )
                )

        return evaluate(self.model, batches(), len(ids), self.cfg["classes"])


def run(folder, name, make_model, attention_classes, args=None):
    folder = Path(folder).resolve()
    ap = arguments("Train one " + name + " model from scratch.")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path.home() / ".cache/icml-attention",
        help="External cache for official source files and prepared arrays",
    )
    ap.add_argument(
        "--offline", action="store_true", help="Do not download a missing source file"
    )
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args(args)
    cfg = configuration(name)
    p = prepare(name, a.data, not a.offline)
    if a.prepare_only:
        print(name, cfg["expected"]["counts"], cfg["expected"]["removed_from_fit"])
        return 0
    arm = attention_name(a.attention)
    device = setup(a.seed, a.device, a.threads)
    epochs = a.epochs if a.epochs is not None else cfg["epochs"]
    max_steps = epochs * math.ceil(cfg["expected"]["counts"]["fit"] / cfg["batch"])
    steps = a.steps if a.steps is not None else max_steps
    if epochs < 1 or not 1 <= steps <= max_steps:
        raise ValueError("Invalid epoch or step budget")
    full = epochs == cfg["epochs"] and steps == max_steps
    job = dict(
        task=name,
        arm=arm,
        seed=a.seed,
        epochs=epochs,
        steps=steps,
        batch=cfg["batch"],
        data_id=digest(cfg["expected"]),
        protocol=cfg["version"],
        full_protocol=full,
    )
    task = Classification(
        make_model(cfg, attention_classes[arm]), Corpus(name, p), cfg, job, device
    )
    out = folder / ("runs" if full else "trials") / arm / f"seed-{a.seed:02d}"
    out = out if full else out / f"steps-{steps}"
    return train_one(task, job, a, out, folder.name)
