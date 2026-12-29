"""Read-only GPT-2 MiniPile uint16 LE splits. Hash & validate before use; never build or modify datasets."""

import hashlib
from common.io import read, digest as digest_json
from pathlib import Path
import numpy as np

FILES = {"train": "train.bin", "validation": "val.bin", "test": "test.bin"}


def scan(root):
    root = Path(root).resolve()
    meta = read(root / "meta.json")
    V = 50257
    if meta.get("tokenizer") != "gpt2" or int(meta.get("vocab_size", -1)) != V:
        raise ValueError(
            'Expected meta.json with tokenizer="gpt2" and vocab_size=50257; do not guess tokenization.'
        )
    if "dataset" in meta and "minipile" not in str(meta["dataset"]).lower():
        raise ValueError("Metadata identifies a different dataset")
    ref = read(Path(__file__).with_name("minipile.json"))["splits"]
    info = {}
    seen = set()
    for s, fn in FILES.items():
        p = root / fn
        st = p.stat()
        n = st.st_size // 2
        h = hashlib.sha256()
        eot = 0
        if n < 2 or st.st_size % 2:
            raise ValueError(f"{fn}: not a nonempty uint16 stream")
        # Legacy caches use null counts and may call validation "n_val". Null is
        # unknown, not zero; authoritative counts come from the bytes we fully scan.
        keys = ("n_validation", "n_val") if s == "validation" else ("n_" + s,)
        for key in keys:
            given = meta.get(key)
            if given is not None and int(given) != n:
                raise ValueError(f"{fn}: count disagrees with metadata {key}")
        with p.open("rb") as f:
            expected = ref[s]
            prefix = f.read(expected["tokens"] * 2)
            f.seek(0)
            if hashlib.sha256(prefix).hexdigest() != expected["sha256"]:
                raise ValueError(
                    f"{fn}: first {expected['tokens']} tokens differ from the official {s} prefix; check split, tokenizer, order, and revision. No jobs started."
                )
            for b in iter(lambda: f.read(4 << 20), b""):
                a = np.frombuffer(b, dtype="<u2")
                h.update(b)
                if int(a.max()) >= V:
                    raise ValueError(f"{fn}: out of GPT-2 vocabulary, wrong format?")
                eot += int(np.count_nonzero(a == 50256))
        st2 = p.stat()
        if (st.st_size, st.st_mtime_ns, st.st_ino) != (
            st2.st_size,
            st2.st_mtime_ns,
            st2.st_ino,
        ):
            raise ValueError("split changed during inspection")
        if eot != expected["documents"]:
            raise ValueError(
                f"{fn}: {eot} document delimiters, expected {expected['documents']}. Possible subset or incorrect packing."
            )
        if h.hexdigest() in seen:
            raise ValueError("Two splits are byte-identical; refusing to evaluate")
        if n != expected["full_tokens"] or h.hexdigest() != expected["full_sha256"]:
            raise ValueError(f"{fn}: full MiniPile split does not match this protocol")
        seen.add(h.hexdigest())
        info[s] = dict(
            file=fn, tokens=n, sha256=h.hexdigest(), mtime_ns=st.st_mtime_ns, eot=eot
        )
    ident = digest_json(
        {
            "tokenizer": "gpt2",
            "vocab": V,
            "splits": {s: (v["tokens"], v["sha256"]) for s, v in info.items()},
        }
    )
    return dict(
        root=str(root),
        id=ident,
        tokenizer="gpt2",
        vocab_size=V,
        metadata=meta,
        splits=info,
    )


class Corpus:
    def __init__(self, manifest):
        m = self.m = manifest
        self.x = {}
        for s, j in m["splits"].items():
            p = Path(m["root"]) / j["file"]
            st = p.stat()
            if st.st_size != j["tokens"] * 2 or st.st_mtime_ns != j["mtime_ns"]:
                raise ValueError(
                    "Data changed after validation; inspect before resuming"
                )
            self.x[s] = np.memmap(p, dtype="<u2", mode="r")

    def batch(self, s, start, b, t, device):
        import torch

        a = self.x[s]
        end = start + b * t + 1
        if min(b, t) <= 0 or start < 0 or end > len(a):
            raise ValueError("next-token batch out of bounds")
        z = torch.from_numpy(a[start:end].astype(np.int64, copy=True)).to(device)
        return z[:-1].view(b, t), z[1:].view(b, t)


def windows(n, t, b, limit=None):
    if min(t, b) <= 0 or n < 2:
        raise ValueError("no next-token pairs or invalid geometry")
    use = n - 1 if limit is None else min(n - 1, limit)
    if use <= 0:
        raise ValueError("zero evaluation targets")
    full, tail = divmod(use, t)
    j = 0
    while j < full:
        bs = min(b, full - j)
        yield j * t, bs, t
        j += bs
    if tail:
        yield full * t, 1, tail
