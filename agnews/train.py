"""Train one ag_news classifier. Run with --help to see all arguments."""

from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import ATTENTION
from common.classification import run
from common.models import TransformerModel


def make_model(c, attention):
    return TransformerModel(
        c["vocabulary"],
        c["width"],
        c["layers"],
        c["heads"],
        c["ff"],
        c["length"],
        num_classes=c["classes"],
        attention_type=attention,
        causal=False,
    )


if __name__ == "__main__":
    raise SystemExit(run(Path(__file__).parent, "ag_news", make_model, ATTENTION))
