"""Prepare Minipile (JeanKaddour/minipile, ~1B tokens of filtered high-quality web text)
with GPT-2 BPE tokenization for the 4-arm scale comparison.

Output (in data_minipile/): train.bin / val.bin / test.bin (uint16 GPT-2 ids,
documents joined with <|endoftext|>) + meta.json.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(HERE, "hf_cache"))
os.makedirs(os.path.join(HERE, "data_minipile"), exist_ok=True)

import tiktoken
from datasets import load_dataset

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token  # 50256
VOCAB = enc.n_vocab  # 50257
assert VOCAB <= 65536, "uint16 storage requires vocab <= 65536"


def encode_split(split_name, out_name):
    out_path = os.path.join(HERE, "data_minipile", out_name)
    if os.path.exists(out_path):
        n = os.path.getsize(out_path) // 2  # uint16
        print(f"{out_name} exists ({n:,} tokens), skipping", flush=True)
        return n
    ds = load_dataset("JeanKaddour/minipile", split=split_name)
    print(f"{split_name}: {len(ds):,} documents", flush=True)
    chunks = []
    n_docs = 0
    for row in ds:
        ids = enc.encode_ordinary(row["text"])
        chunks.append(np.asarray(ids, dtype=np.uint16))
        chunks.append(np.asarray([EOT], dtype=np.uint16))
        n_docs += 1
        if n_docs % 50000 == 0:
            print(f"  encoded {n_docs:,} docs", flush=True)
    arr = np.concatenate(chunks)
    arr.tofile(out_path)
    n_tok = int(len(arr))
    print(f"{out_name}: {n_tok:,} tokens", flush=True)
    del chunks, arr
    return n_tok


if __name__ == "__main__":
    n = {}
    n["train"] = encode_split("train", "train.bin")
    n["val"] = encode_split("validation", "val.bin")
    n["test"] = encode_split("test", "test.bin")
    assert all(isinstance(v, int) and v > 0 for v in n.values()), f"token counts missing: {n}"
    meta = {"vocab_size": VOCAB, "tokenizer": "gpt2", "dataset": "JeanKaddour/minipile",
            "n_train": n["train"], "n_val": n["val"], "n_test": n["test"]}
    with open(os.path.join(HERE, "data_minipile", "meta.json"), "w") as f:
        json.dump(meta, f)
    print("meta:", meta, flush=True)
