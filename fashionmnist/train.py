"""Train one fashion_mnist classifier. Run with --help to see all arguments."""

from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import ATTENTION
from common.classification import run
from common.models import PatchClassifier


def make_model(c, attention):
    return PatchClassifier(
        c["side"],
        c["patch"],
        c["channels"],
        c["width"],
        c["layers"],
        c["heads"],
        c["ff"],
        c["classes"],
        attention_type=attention,
    )


if __name__ == "__main__":
    raise SystemExit(run(Path(__file__).parent, "fashion_mnist", make_model, ATTENTION))
