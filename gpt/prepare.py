"""Pack a local MiniPile snapshot into the required immutable GPT-2 token files."""

from pathlib import Path
import argparse, collections, contextlib, hashlib, importlib.metadata, json, os, re, shutil, tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(HERE.parent))
from gpt.data import FILES, scan
from common.io import save as atomic_json, read, syncdir, lock

REFERENCE = HERE / "minipile.json"


def layout(base):
    if not base.is_dir():
        raise FileNotFoundError(base)
    # Either the HF snapshots' data/ directory, a flat shard folder, or split-named directories.
    parents = [p for p in [base, base / "data"] if p.is_dir()]
    all_paths = set()
    for p in parents:
        for ext in ("parquet", "jsonl", "arrow"):
            all_paths.update(p.glob("*." + ext))
            for s in [*FILES, "val"]:
                all_paths.update((p / s).glob("*." + ext))
    groups = collections.defaultdict(lambda: {s: [] for s in FILES})
    for p in sorted(all_paths):
        if not p.is_file():
            continue
        match = re.match(
            r"^(?:minipile[-_])?(train|validation|val|test)(?:[-_]|$)", p.stem, re.I
        )
        split = match.group(1).lower() if match else p.parent.name.lower()
        if split == "val":
            split = "validation"
        if split in FILES:
            groups[p.suffix[1:]][split].append(p)
    complete = [(f, ls) for f, ls in groups.items() if all(ls.values())]
    if len(complete) != 1:
        raise ValueError(
            "Expected one complete local Parquet, JSONL or Arrow layout. Select one snapshot/shard directory; will not guess or download."
        )
    kind, mapping = complete[0]
    for s, paths in mapping.items():
        if len({p.parent for p in paths}) != 1:
            raise ValueError(f"{s}: ambiguous multiple source directories")
        hits = [
            re.fullmatch(
                r"(?:minipile[-_])?(?:train|validation|val|test)[-_](\d+)-of-(\d+)(?:-[a-f0-9]+)?",
                p.stem,
                re.I,
            )
            for p in paths
        ]
        if len(paths) > 1 or any(hits):
            if not all(hits):
                raise ValueError(
                    f"{s}: ambiguous shard order; expected numbered shards"
                )
            by_no = {int(m[1]): p for m, p in zip(hits, paths)}
            if {int(m[2]) for m in hits} != {len(paths)} or set(by_no) != set(
                range(len(paths))
            ):
                raise ValueError(f"{s}: missing or duplicate shards")
            mapping[s] = [by_no[i] for i in range(len(paths))]
    return kind, mapping


def text_batches(kind, paths, split):
    for p in paths:
        if kind == "jsonl":
            with p.open(encoding="utf-8") as f:
                buf = []
                for line in f:
                    buf.append(json.loads(line)["text"])
                    if len(buf) == 128:
                        yield buf
                        buf = []
                if buf:
                    yield buf
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq

            with contextlib.ExitStack() as stack:
                if kind == "parquet":
                    reader = pq.ParquetFile(p)
                    stack.callback(reader.close)
                    batches = reader.iter_batches(batch_size=128, columns=["text"])
                elif kind == "arrow":
                    f = stack.enter_context(pa.memory_map(str(p), "r"))
                    try:
                        reader = pa.ipc.open_stream(f)
                        batches = iter(reader)
                    except pa.ArrowInvalid:
                        f.seek(0)
                        reader = pa.ipc.open_file(f)
                        batches = (
                            reader.get_batch(i)
                            for i in range(reader.num_record_batches)
                        )
                else:
                    raise ValueError(kind)
                for b in batches:
                    j = b.schema.get_field_index("text")
                    if j < 0:
                        raise ValueError(f"No text column: {p}")
                    col = b.column(j)
                    for start in range(0, len(col), 128):
                        yield col.slice(start, 128).to_pylist()


def prepare(source, destination):
    base = Path(source).resolve()
    dst = Path(destination).resolve()
    if base == dst or base in dst.parents or dst in base.parents:
        raise ValueError("Raw source and new token cache must be disjoint")
    if dst.exists():
        raise FileExistsError(f"Will not overwrite {dst}")
    kind, mapping = layout(base)
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    ref = read(REFERENCE)["splits"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with lock(dst.with_name("." + dst.name + ".prepare.lock")):
        if dst.exists():
            raise FileExistsError(dst)
        temp = Path(
            tempfile.mkdtemp(dir=dst.parent, prefix="." + dst.name + ".packing-")
        )
        counts = {}
        docs = {}
        try:
            for s, fn in FILES.items():
                n = 0
                rows = 0
                prefix = bytearray()
                required = 2 * ref[s]["tokens"]
                verified = False
                with (temp / fn).open("xb") as f:
                    for texts in text_batches(kind, mapping[s], s):
                        if not all(isinstance(t, str) for t in texts):
                            raise TypeError(f"{s}: non-text row")
                        batch = enc.encode_ordinary_batch(texts, num_threads=2)
                        for ids in batch:
                            ids.append(enc.eot_token)
                            z = np.asarray(ids, dtype="<u2").tobytes()
                            f.write(z)
                            n += len(ids)
                            rows += 1
                            if not verified:
                                prefix.extend(z[: max(0, required - len(prefix))])
                                if len(prefix) == required:
                                    if (
                                        hashlib.sha256(prefix).hexdigest()
                                        != ref[s]["sha256"]
                                    ):
                                        raise ValueError(
                                            f"{s}: rows do not start with the reference MiniPile split"
                                        )
                                    verified = True
                        if rows > ref[s]["documents"]:
                            raise ValueError(f"{s}: excess documents")
                    f.flush()
                    os.fsync(f.fileno())
                if not verified or rows != ref[s]["documents"]:
                    raise ValueError(
                        f"{s}: incomplete source; observed {rows} documents"
                    )
                counts["n_" + s] = n
                docs[s] = rows
                print(f"{s}: {rows:,} documents, {n:,} tokens", flush=True)
            provenance = dict(
                format=kind,
                source=str(base),
                sources={s: [str(p) for p in v] for s, v in mapping.items()},
                documents=docs,
                tiktoken=importlib.metadata.version("tiktoken"),
            )
            atomic_json(
                temp / "meta.json",
                dict(
                    dataset="JeanKaddour/minipile",
                    tokenizer="gpt2",
                    vocab_size=50257,
                    packing="ordinary + one EOT per document, source order",
                    local_source=provenance,
                    **counts,
                ),
            )
            scan(temp)
            os.rename(temp, dst)
            syncdir(dst.parent)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument(
        "--download",
        action="store_true",
        help="Fetch the pinned MiniPile Parquet files into --source first",
    )
    args = ap.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="JeanKaddour/minipile",
            repo_type="dataset",
            revision=read(REFERENCE)["dataset_api_revision_at_observation"],
            allow_patterns=["data/*.parquet"],
            local_dir=args.source,
        )
    print("Verified MiniPile cache:", prepare(args.source, args.cache))
