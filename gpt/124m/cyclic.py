"""Train the 124m cyclic MiniPile experiment."""

from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from main import CyclicAttention
from gpt.train import run

if __name__ == "__main__":
    raise SystemExit(run("124m", "cyclic", CyclicAttention))
