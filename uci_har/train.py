"""Train one uci_har classifier. Run with --help to see all arguments."""

from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import ATTENTION
from common.classification import run
from uci_har.model import Inertial


def make_model(c, attention):
    return Inertial(attention, c["width"], c["heads"], c["layers"])


if __name__ == "__main__":
    raise SystemExit(run(Path(__file__).parent, "uci_har", make_model, ATTENTION))
