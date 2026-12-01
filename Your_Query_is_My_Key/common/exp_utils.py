"""Shared experiment plumbing: seeding, curve IO."""
import os

import numpy as np
import torch


def curves_path(out_dir: str, stem: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"{stem}_curves.npz")


def save_curves(path: str, **arrays) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_curves(path: str):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def set_threads(n: int) -> None:
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(n)
    torch.set_num_threads(n)
