"""Pinned dataset readers and label-blind fit/validation/test separation."""

import hashlib, io, json, os, shutil, tempfile, urllib.request, zipfile
from pathlib import Path
import numpy as np
from .io import ROOT, read, sha, lock

FOLDERS = {
    "mnist": "mnist",
    "fashion_mnist": "fashionmnist",
    "cifar10": "cifar10",
    "ag_news": "agnews",
    "uci_har": "uci_har",
}
SIZES = {
    "mnist": (60000, 10000, 10),
    "fashion_mnist": (60000, 10000, 10),
    "cifar10": (50000, 10000, 10),
    "ag_news": (120000, 7600, 4),
    "uci_har": (7352, 2947, 6),
}
SIGNALS = [a + "_" + b for a in ("body_acc", "body_gyro", "total_acc") for b in "xyz"]


def configuration(name):
    return read(ROOT / FOLDERS[name] / "config.json")


def raw_file(root, spec, fetch):
    root.mkdir(exist_ok=True, parents=True)
    p = root / spec["file"]
    if not p.exists():
        if not fetch:
            raise FileNotFoundError(p)
        temp = p.with_suffix("." + str(os.getpid()) + ".part")
        try:
            with (
                urllib.request.urlopen(
                    urllib.request.Request(
                        spec["url"], headers={"User-Agent": "icml-cpu/1"}
                    ),
                    timeout=90,
                ) as src,
                temp.open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst, 1 << 20)
            if temp.stat().st_size != spec["size"] or sha(temp) != spec["sha256"]:
                raise ValueError("source mismatch: " + p.name)
            os.replace(temp, p)
        finally:
            temp.unlink(missing_ok=True)
    if p.stat().st_size != spec["size"] or sha(p) != spec["sha256"]:
        raise ValueError("source mismatch: " + p.name)
    return p


def encode(text):
    # PAD=0 and CLS=1 never occur as word IDs. Stateless hashing: no test-fitted vocabulary.
    out = np.zeros(64, dtype="<u2")
    out[0] = 1
    for j, s in enumerate(text.casefold().split()[:63], 1):
        out[j] = (
            2
            + int.from_bytes(
                hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little"
            )
            % 10000
        )
    return out


def parquet_split(d, p, n):
    from PIL import Image
    import pyarrow.parquet as pq

    f = pq.ParquetFile(p)
    assert f.metadata.num_rows == n
    labels = np.empty(n, dtype="<i8")
    text = d == "ag_news"
    color = d == "cifar10"
    side = 32 if color else 28
    xs = (
        np.empty((n, 64), dtype="<u2")
        if text
        else np.empty((n, 3 if color else 1, side, side), dtype="u1")
    )
    col = "text" if text else ("img" if color else "image")
    offset = 0
    for b in f.iter_batches(batch_size=512, columns=[col, "label"], use_threads=False):
        values = b.to_pydict()
        k = len(values["label"])
        labels[offset : offset + k] = values["label"]
        for i, v in enumerate(values[col], offset):
            if text:
                xs[i] = encode(v)
            else:
                with Image.open(io.BytesIO(v["bytes"])) as im:
                    if im.size != (side, side) or im.mode != ("RGB" if color else "L"):
                        raise ValueError("unexpected image geometry")
                    a = np.asarray(im)
                    xs[i] = a.transpose(2, 0, 1) if color else a[None]
        offset += k
    assert offset == n
    return xs, labels


def har_arrays(p):
    with zipfile.ZipFile(p) as outer:
        packed = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    with zipfile.ZipFile(packed) as z:
        for split, n in zip(("train", "test"), SIZES["uci_har"][:2]):
            base = "UCI HAR Dataset/" + split + "/"

            def arr(rel, dtype):
                with z.open(base + rel) as f:
                    return np.loadtxt(f, dtype=dtype)

            x = np.empty((n, 128, 9), dtype="<f4")
            for i, s in enumerate(SIGNALS):
                x[:, :, i] = arr("Inertial Signals/" + s + "_" + split + ".txt", "<f4")
            y = arr("y_" + split + ".txt", "<i8") - 1
            subjects = arr("subject_" + split + ".txt", "<i8")
            assert y.shape == subjects.shape == (n,) and np.isfinite(x).all()
            yield split, x, y, subjects


def partition(y, subjects=None):
    if subjects is not None:
        ids = np.arange(len(y))
        val = np.isin(subjects, [5, 25])
        assert set(subjects[val]) == {5, 25}
        return ids[~val], ids[val]
    rng = np.random.default_rng(2026)
    valid = []
    for c in sorted(set(y.tolist())):
        ix = np.flatnonzero(y == c)
        valid.extend(rng.permutation(ix)[: max(1, len(ix) // 20)].tolist())
    val = np.sort(np.asarray(valid, dtype="<i8"))
    return np.setdiff1d(np.arange(len(y)), val), val


def clean_fit_indices(train_x, test_x, fit, val):
    """Compare exactly the representation seen by the model. Never inspect held-out labels."""

    def key(x):
        return hashlib.sha256(memoryview(x).cast("B")).digest()

    held_test = {key(row) for row in test_x}
    held_val = {key(train_x[i]) for i in val}
    if held_test & held_val:
        raise ValueError("Fixed validation and official test have overlapping inputs")
    keep = []
    removed_test = removed_val = 0
    for i in fit:
        v = key(train_x[i])
        if v in held_test:
            removed_test += 1
        elif v in held_val:
            removed_val += 1
        else:
            keep.append(i)
    return np.asarray(keep, dtype="<i8"), {
        "fit_matches_test": removed_test,
        "fit_matches_validation": removed_val,
    }


def validate_disjoint(folder):
    load = lambda n: np.load(folder / (n + ".npy"), allow_pickle=False, mmap_mode="r")
    fit = load("fit_idx")
    val = load("val_idx")
    x = load("train_x")
    tx = load("test_x")
    if (
        fit.min() < 0
        or val.min() < 0
        or max(fit.max(), val.max()) >= len(x)
        or len(np.unique(fit)) != len(fit)
        or len(np.unique(val)) != len(val)
        or np.intersect1d(fit, val).size
    ):
        raise ValueError("invalid row selectors")
    kept, removed = clean_fit_indices(x, tx, fit, val)
    if any(removed.values()) or not np.array_equal(kept, fit):
        raise ValueError("overlapping fit and held-out model inputs")


def materialize(name, raw, stage, download=False):
    """Create a complete candidate set before atomic installation. Original test arrays are never filtered."""
    stage.mkdir()
    paths = {
        s: raw_file(raw, v, download) for s, v in configuration(name)["sources"].items()
    }
    nt, ne, classes = SIZES[name]

    def save(k, a):
        np.save(stage / (k + ".npy"), a, allow_pickle=False)

    def pairs():
        if name == "uci_har":
            yield from har_arrays(paths["archive"])
        else:
            for split, n in [("train", nt), ("test", ne)]:
                x, y = parquet_split(name, paths[split], n)
                yield split, x, y, None

    for s, x, y, sub in pairs():
        if (
            len(x) != len(y)
            or len(y) != (nt if s == "train" else ne)
            or set(np.unique(y)) != set(range(classes))
        ):
            raise ValueError("invalid official split")
        save(s + "_x", x)
        save(s + "_y", y)
        if sub is not None:
            save(s + "_subjects", sub)

    def load(k):
        return np.load(stage / (k + ".npy"), mmap_mode="r", allow_pickle=False)

    x = load("train_x")
    y = load("train_y")
    xt = load("test_x")
    yt = load("test_y")
    sub = load("train_subjects") if name == "uci_har" else None
    eligible, val = partition(y, sub)
    fit, removed = clean_fit_indices(x, xt, eligible, val)
    save("fit_idx", fit)
    save("val_idx", val.astype("<i8"))
    counts = {"fit": len(fit), "val": len(val), "test": len(yt)}
    people = {}
    if len(fit) + len(val) + sum(removed.values()) != nt:
        raise ValueError("lost training rows")
    balance = {
        k: np.bincount(a, minlength=classes).tolist()
        for k, a in [("fit", y[fit]), ("val", y[val]), ("test", yt)]
    }
    assert all(min(v) > 0 for v in balance.values())
    if sub is not None:
        people = {
            k: np.unique(v).tolist()
            for k, v in [
                ("fit", sub[fit]),
                ("val", sub[val]),
                ("test", load("test_subjects")),
            ]
        }
        fs, vs, ts = (set(people[k]) for k in ("fit", "val", "test"))
        assert not (fs & vs or fs & ts or vs & ts) and len(fs | vs | ts) == 30
        z = x[fit].astype(np.float64)
        mean = z.mean(axis=(0, 1))
        sd = z.std(axis=(0, 1))
        assert np.all(sd > 1e-6)
        save("fit_mean", mean.astype("<f4"))
        save("fit_std", sd.astype("<f4"))
    validate_disjoint(stage)
    return dict(
        version=2,
        dataset=name,
        classes=classes,
        counts=counts,
        class_counts=balance,
        subjects=people,
        removed_from_fit=removed,
        sources={s: v["sha256"] for s, v in configuration(name)["sources"].items()},
        files={p.name: sha(p) for p in sorted(stage.glob("*.npy"))},
    )


def verify(folder, expected):
    if read(folder / "manifest.json") != expected or any(
        sha(folder / f) != h for f, h in expected["files"].items()
    ):
        raise ValueError(
            "prepared data do not match the frozen protocol: " + str(folder)
        )
    validate_disjoint(folder)


def prepare(name, base, download=True):
    base = Path(base).expanduser().resolve()
    if base == ROOT or ROOT in base.parents:
        raise ValueError("Keep the raw dataset cache outside the project directory")
    dest = base / "prepared"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / name
    expected = configuration(name)["expected"]
    if not out.exists():
        with lock(base / (name + ".lock"), wait=True):
            if out.exists():
                verify(out, expected)
                return out
            with tempfile.TemporaryDirectory(dir=dest, prefix=".prepare-") as td:
                stage = Path(td) / name
                meta = materialize(name, base / "raw", stage, download)
                if meta != expected:
                    raise ValueError(
                        "Prepared data differ from pinned source and split configuration: "
                        + name
                    )
                (stage / "manifest.json").write_text(
                    json.dumps(meta, sort_keys=True, indent=2) + "\n"
                )
                os.rename(stage, out)
    verify(out, expected)
    return out


import torch


class Corpus:
    def __init__(self, name, folder):
        self.name = name

        def load(n):
            return np.load(folder / (n + ".npy"), mmap_mode="r", allow_pickle=False)

        self.x = {s: load(s + "_x") for s in ("train", "test")}
        self.y = {s: load(s + "_y") for s in ("train", "test")}
        self.fit = load("fit_idx")
        self.val = load("val_idx")
        self.test = np.arange(len(self.y["test"]))
        self.cache = None
        if name == "uci_har":
            self.mean = load("fit_mean")
            self.std = load("fit_std")

    def batch(self, split, idx):
        a = self.x[split][idx]
        y = self.y[split][idx]
        if self.name == "ag_news":
            x = torch.from_numpy(a.astype(np.int64))
        elif self.name == "uci_har":
            x = torch.from_numpy((a - self.mean) / self.std)
        else:
            x = torch.from_numpy(a).to(torch.float32).div_(127.5).sub_(1)
        return x, torch.from_numpy(y.astype(np.int64, copy=False))

    def order(self, seed, epoch):
        if self.cache is None or self.cache[0] != (seed, epoch):
            gen = np.random.default_rng(np.random.SeedSequence([20261229, seed, epoch]))
            self.cache = ((seed, epoch), gen.permutation(self.fit))
        return self.cache[1]
