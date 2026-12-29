"""Small portable helpers for scientific run records and checkpoints."""

import contextlib
import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_id(paths):
    return digest({p: sha(ROOT / p) for p in sorted(set(paths))})


def syncdir(path):
    if os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path, emit):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(
        dir=path.parent, prefix="." + path.name + ".", suffix=".partial"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            emit(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
        syncdir(path.parent)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def save(path, value):
    atomic(
        path,
        lambda f: f.write(
            (
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
        ),
    )


@contextlib.contextmanager
def lock(path, wait=False):
    """An OS file lock is released automatically if a trainer exits."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt

            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    if not wait:
                        raise
                    import time

                    time.sleep(0.25)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def cpu_code(experiment):
    paths = [
        "main.py",
        "common/io.py",
        "common/training.py",
        "common/models.py",
        f"{experiment}/config.json",
        f"{experiment}/train.py",
    ]
    if experiment == "maqr":
        paths.append("maqr/batches.py")
    else:
        paths.extend(["common/data.py", "common/classification.py"])
        if experiment == "uci_har":
            paths.append("uci_har/model.py")
    return source_id(paths)


def gpt_code(size, arm):
    return source_id(
        [
            "main.py",
            "common/io.py",
            "gpt/model.py",
            "gpt/train.py",
            "gpt/data.py",
            "gpt/minipile.json",
            f"gpt/{size}/config.json",
            f"gpt/{size}/{arm}.py",
        ]
    )
