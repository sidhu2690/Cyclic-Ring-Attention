"""Multi-query associative recall (MQAR), using the Table I grid."""

from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from main import ATTENTION, attention_name
from common.io import read, digest
from common.models import TransformerModel
from common.training import arguments, evaluate, setup, train_one
from maqr.batches import generate_mqar_batch

HERE = Path(__file__).resolve().parent


class Recall:
    recall = True

    def __init__(self, job, attention, dev):
        self.job = job
        self.device = dev
        d = job["width"]
        h = job["heads"]
        s = job["pairs"]
        self.model = TransformerModel(
            256, d, 2, h, 4 * d, 2 * s + 1, attention_type=attention, causal=True
        ).to(dev)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=job["lr"])
        self.panel = None

    def seen(self, i):
        return i * 128

    def batch(self, i):
        return generate_mqar_batch(
            128,
            self.job["pairs"],
            256,
            self.job["seed"] * 1000003 + i,
            device=self.device,
        )

    def objective(self, x, y):
        return F.cross_entropy(self.model(x).transpose(1, 2), y, ignore_index=-100)

    def eval_due(self, i):
        return i % 500 == 0

    def score(self, split):
        if self.panel is None:
            self.panel = [
                generate_mqar_batch(
                    1024, self.job["pairs"], 256, 99173 + self.job["seed"] * 1009 + k
                )
                for k in range(0, 8192, 1024)
            ]

        def blocks():
            for x, y in self.panel:
                for lo in range(0, len(x), 64):
                    yield (
                        x[lo : lo + 64].to(self.device),
                        y[lo : lo + 64, -1].to(self.device),
                    )

        return evaluate(self.model, blocks(), 8192, 256, recall=True)


def main(argv=None):
    c = read(HERE / "config.json")
    p = arguments("Run one configuration from MQAR Table I.")
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--regime", choices=sorted(c["regimes"]), default="C")
    a = p.parse_args(argv)
    row = [a.pairs, a.width, a.heads, a.regime]
    if row not in c["rows"]:
        raise ValueError("This combination is not a Table I row. See maqr/config.json.")
    n, lr = c["regimes"][a.regime]
    steps = n if a.steps is None else a.steps
    if not 1 <= steps <= n:
        raise ValueError("Invalid optimizer budget")
    arm = attention_name(a.attention)
    j = dict(
        task="mqar",
        pairs=a.pairs,
        width=a.width,
        heads=a.heads,
        regime=a.regime,
        seed=a.seed,
        arm=arm,
        steps=steps,
        lr=lr,
        batch=128,
        data_id=digest({"generator": "Table I", "paper": c["upstream_commit"]}),
        full_protocol=steps == n,
    )
    dev = setup(a.seed, a.device, a.threads)
    task = Recall(j, ATTENTION[arm], dev)
    name = f"s{a.pairs:02d}-d{a.width:03d}-h{a.heads:02d}-{a.regime.lower()}"
    out = (
        HERE / ("runs" if steps == n else "trials") / name / arm / f"seed-{a.seed:02d}"
    )
    if steps != n:
        out = out / f"steps-{steps}"
    return train_one(task, j, a, out, "maqr")


if __name__ == "__main__":
    raise SystemExit(main())
