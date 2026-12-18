import hashlib
import json
import pickle
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,"


def seed_all(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


def generate_mqar_batch(
  batch_size,
  sequence_pairs,
  vocabulary_size,
  seed,
  device="cpu",
):
  generator = np.random.default_rng(seed)
  sequence_length = 2 * sequence_pairs + 1
  tokens = np.zeros((batch_size, sequence_length), dtype=np.int64)
  targets = np.full((batch_size, sequence_length), -100, dtype=np.int64)
  for row in range(batch_size):
    if vocabulary_size < 4:
      raise ValueError("vocabulary_size must be at least 4")
    if sequence_pairs > vocabulary_size:
      raise ValueError("sequence_pairs cannot exceed vocabulary_size")
    key_pool = np.arange(vocabulary_size)
    value_pool = np.arange(vocabulary_size)
    keys = generator.choice(key_pool, size=sequence_pairs, replace=False)
    values = generator.choice(value_pool, size=sequence_pairs, replace=False)
    query_index = generator.integers(0, sequence_pairs)
    for index, (key, value) in enumerate(zip(keys, values)):
      tokens[row, 2 * index] = key
      tokens[row, 2 * index + 1] = value
    tokens[row, 2 * sequence_pairs] = keys[query_index]
    targets[row, 2 * sequence_pairs] = values[query_index]
  return (
    torch.from_numpy(tokens).to(device),
    torch.from_numpy(targets).to(device),
  )


def mqar_accuracy(logits, targets):
  mask = targets.ne(-100)
  correct = logits.argmax(dim=-1).eq(targets) & mask
  return correct.sum().item() / max(1, mask.sum().item())


def normalize_characters(text):
  translated = []
  for character in text:
    if character in ALPHABET:
      translated.append(character)
    elif character in "\n\r\t":
      translated.append(" ")
  return "".join(translated)


def download_text(url, path):
  path = Path(path)
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)
  return path.read_text(errors="ignore")


def build_character_corpus(cache_path, target_bytes=276 * 1024):
  cache_path = Path(cache_path)
  normalized_path = cache_path.with_suffix(".normalized.txt")
  if normalized_path.exists() and normalized_path.stat().st_size >= target_bytes:
    return normalized_path.read_text()[:target_bytes]
  sources = [
    (
      "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
      cache_path.parent / "pride.txt",
    ),
    (
      "https://www.gutenberg.org/cache/epub/11/pg11.txt",
      cache_path.parent / "alice.txt",
    ),
    (
      "https://www.gutenberg.org/cache/epub/84/pg84.txt",
      cache_path.parent / "frankenstein.txt",
    ),
    (
      "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
      cache_path.parent / "moby-dick.txt",
    ),
  ]
  chunks = []
  total = 0
  for url, path in sources:
    text = normalize_characters(download_text(url, path))
    chunks.append(text)
    total += len(text)
    if total >= target_bytes:
      break
  corpus = "".join(chunks)[:target_bytes]
  cache_path.parent.mkdir(parents=True, exist_ok=True)
  normalized_path.write_text(corpus)
  return corpus


class CharacterDataset(Dataset):
  def __init__(self, corpus, sequence_length, alphabet=ALPHABET):
    self.corpus = corpus
    self.sequence_length = sequence_length
    self.alphabet = alphabet
    self.stoi = {character: index for index, character in enumerate(alphabet)}
    self.encoded = np.asarray([self.stoi[character] for character in corpus], dtype=np.int64)

  def __len__(self):
    return max(0, len(self.encoded) - self.sequence_length - 1)

  def __getitem__(self, index):
    sequence = self.encoded[index : index + self.sequence_length + 1]
    return (
      torch.from_numpy(sequence[:-1].copy()),
      torch.from_numpy(sequence[1:].copy()),
    )


def _balanced_dyck2(length, rng):
  if length % 2 != 0:
    raise ValueError("dyck2 length must be even")

  def make(pair_count):
    if pair_count == 0:
      return []
    inner_pairs = int(rng.integers(0, pair_count))
    rest_pairs = pair_count - 1 - inner_pairs
    opening = int(rng.integers(0, 2)) * 2
    return (
      [opening]
      + make(inner_pairs)
      + [opening + 1]
      + make(rest_pairs)
    )

  return np.asarray(make(length // 2), dtype=np.int64)


def generate_binary_language(task, length, rng, label=None):
  if task == "first":
    bits = rng.integers(0, 2, size=length)
    if label is None:
      label = int(bits[0])
    else:
      bits[0] = label
  elif task == "parity":
    bits = rng.integers(0, 2, size=length)
    if label is None:
      label = int(bits.sum() % 2)
    elif length:
      current = int(bits.sum() % 2)
      if current != label:
        bits[-1] = 1 - bits[-1]
  elif task == "cycle3":
    bits = rng.integers(0, 2, size=length)
    if label is None:
      label = int(bits.sum() % 3 == 0)
    elif length >= 2:
      wanted = 0 if label else 1
      remainder = int(bits[2:].sum() % 3)
      for first in (0, 1):
        for second in (0, 1):
          if (first + second + remainder) % 3 == wanted:
            bits[0] = first
            bits[1] = second
            break
        else:
          continue
        break
  elif task == "dyck2":
    if label is None:
      label = int(rng.integers(0, 2))
    if label:
      bits = _balanced_dyck2(length, rng)
    else:
      for _ in range(100):
        bits = rng.integers(0, 4, size=length, dtype=np.int64)
        if not _is_balanced_dyck2(bits):
          break
      else:
        bits = np.ones(length, dtype=np.int64)
  else:
    raise ValueError(f"unknown binary language: {task}")
  return bits.astype(np.int64), label


def _is_balanced_dyck2(sequence):
  balances = [0, 0]
  for token in sequence:
    token = int(token)
    if token in (0, 2):
      balances[token // 2] += 1
    else:
      pair = (token - 1) // 2
      if balances[pair] == 0:
        return False
      balances[pair] -= 1
  return balances == [0, 0]


class FormalLanguageDataset(Dataset):
  def __init__(self, task, length, size, seed):
    self.task = task
    self.length = length
    self.size = size
    self.seed = seed

  def __len__(self):
    return self.size

  def __getitem__(self, index):
    label = index % 2
    rng = np.random.default_rng(self.seed * 1000003 + index)
    sequence, label = generate_binary_language(
      self.task, self.length, rng, label=label
    )
    return torch.from_numpy(sequence), torch.tensor(label, dtype=torch.long)


def generate_listops(rng, max_depth=4, max_length=64):
  def make(depth):
    if depth == 0 or rng.random() < 0.35:
      return str(rng.integers(0, 10))
    operator = rng.choice(["MAX", "MIN", "SUM", "MOD"])
    arity = 2 if operator == "MOD" else int(rng.integers(2, 5))
    children = [make(depth - 1) for _ in range(arity)]
    return f"({operator} {' '.join(children)})"

  def evaluate(text):
    tokens = text.replace("(", " ( ").replace(")", " ) ").split()
    position = 0

    def parse():
      nonlocal position
      if tokens[position].isdigit():
        value = int(tokens[position])
        position += 1
        return value
      position += 1
      operator = tokens[position]
      position += 1
      values = []
      while tokens[position] != ")":
        values.append(parse())
      position += 1
      if operator == "MAX":
        return max(values)
      if operator == "MIN":
        return min(values)
      if operator == "SUM":
        return sum(values)
      return values[0] % values[1] if values[1] else values[0]

    value = parse() % 10
    return value, tokens

  for _ in range(100):
    expression = make(max_depth)
    value, tokens = evaluate(expression)
    if len(tokens) <= max_length:
      vocabulary = ["PAD", "(", ")", "MAX", "MIN", "SUM", "MOD"] + [str(i) for i in range(10)]
      token_ids = [vocabulary.index(token) for token in tokens]
      token_ids.extend([0] * (max_length - len(token_ids)))
      return np.asarray(token_ids, dtype=np.int64), value
  return generate_listops(rng, max_depth=max_depth, max_length=max_length)


class ListOpsDataset(Dataset):
  def __init__(self, size, seed, max_depth=4, max_length=64, balanced=True):
    self.size = size
    self.seed = seed
    self.max_depth = max_depth
    self.max_length = max_length
    self.balanced = balanced

  def __len__(self):
    return self.size

  def __getitem__(self, index):
    target = index % 10 if self.balanced else None
    for attempt in range(200):
      rng = np.random.default_rng(
        self.seed * 1000003 + index * 1009 + attempt
      )
      sequence, label = generate_listops(
        rng, max_depth=self.max_depth, max_length=self.max_length
      )
      if target is None or label == target:
        return (
          torch.from_numpy(sequence),
          torch.tensor(label, dtype=torch.long),
        )
    raise RuntimeError("could not generate a balanced ListOps example")


class AGNewsDataset(Dataset):
  def __init__(self, split, max_length=64, vocabulary_size=10000):
    from datasets import load_dataset

    dataset = load_dataset("fancyzhx/ag_news", split=split)
    self.texts = dataset["text"]
    self.labels = dataset["label"]
    self.max_length = max_length
    self.vocabulary_size = vocabulary_size

  def __len__(self):
    return len(self.texts)

  def encode(self, text):
    tokens = [
      1 + (int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "little")
           % (self.vocabulary_size - 1))
      for token in text.split()
    ]
    tokens = tokens[: self.max_length]
    tokens.extend([0] * (self.max_length - len(tokens)))
    return np.asarray(tokens, dtype=np.int64)

  def __getitem__(self, index):
    return (
      torch.from_numpy(self.encode(self.texts[index])),
      torch.tensor(self.labels[index], dtype=torch.long),
    )


class CIFAR10Dataset(Dataset):
  URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

  def __init__(self, root, train=True):
    root = Path(root)
    archive = root / "cifar-10-python.tar.gz"
    extracted = root / "cifar-10-batches-py"
    if not extracted.exists():
      root.mkdir(parents=True, exist_ok=True)
      if not archive.exists():
        urllib.request.urlretrieve(self.URL, archive)
      with tarfile.open(archive, "r:gz") as handle:
        handle.extractall(root, filter="data")
    filenames = (
      [f"data_batch_{index}" for index in range(1, 6)]
      if train
      else ["test_batch"]
    )
    images = []
    labels = []
    for filename in filenames:
      with open(extracted / filename, "rb") as handle:
        batch = pickle.load(handle, encoding="bytes")
      images.append(np.asarray(batch[b"data"], dtype=np.uint8))
      labels.extend(batch[b"labels"])
    self.images = np.concatenate(images).reshape(-1, 3, 32, 32)
    self.labels = np.asarray(labels, dtype=np.int64)

  def __len__(self):
    return len(self.labels)

  def __getitem__(self, index):
    image = self.images[index].astype(np.float32) / 255.0
    image = (image - 0.5) / 0.5
    return torch.from_numpy(image), torch.tensor(self.labels[index], dtype=torch.long)


class MiniPileSplitStore:
  """Memory-mapped GPT-2 token splits for MiniPile."""

  SPLITS = {
    "train": "train.bin",
    "validation": "val.bin",
    "test": "test.bin",
  }

  def __init__(self, path):
    self.path = Path(path)
    self.metadata = json.loads((self.path / "meta.json").read_text())
    self.arrays = {
      split: np.memmap(self.path / filename, dtype=np.uint16, mode="r")
      for split, filename in self.SPLITS.items()
    }
    self.vocab_size = int(self.metadata["vocab_size"])
    self.tokenizer = self.metadata["tokenizer"]

  @property
  def train_tokens(self):
    return len(self.arrays["train"])

  @property
  def validation_tokens(self):
    return len(self.arrays["validation"])

  @property
  def test_tokens(self):
    return len(self.arrays["test"])

  def sample(self, batch_size, sequence_length, start, split="train", device="cpu"):
    if batch_size <= 0 or sequence_length <= 0:
      raise ValueError("batch_size and sequence_length must be positive")
    if split not in self.arrays:
      raise ValueError(f"unknown split: {split}")
    array = self.arrays[split]
    required = batch_size * sequence_length + 1
    if start < 0 or start + required > len(array):
      raise ValueError("batch exceeds token split")
    block = np.asarray(array[start : start + required])
    inputs = torch.from_numpy(
      block[:-1].reshape(batch_size, sequence_length).copy()
    ).long()
    targets = torch.from_numpy(
      block[1:].reshape(batch_size, sequence_length).copy()
    ).long()
    return inputs.to(device), targets.to(device)

  @staticmethod
  def build(path):
    from datasets import load_dataset
    import tiktoken

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    metadata_path = path / "meta.json"
    if metadata_path.exists() and all(
      (path / filename).exists() for filename in MiniPileSplitStore.SPLITS.values()
    ):
      return MiniPileSplitStore(path)

    encoding = tiktoken.get_encoding("gpt2")
    end_of_text = np.asarray([encoding.eot_token], dtype=np.uint16)
    counts = {}
    for split, filename in MiniPileSplitStore.SPLITS.items():
      output_path = path / filename
      temporary_path = path / f"{filename}.tmp"
      written = 0
      dataset = load_dataset("JeanKaddour/minipile", split=split, streaming=True)
      with temporary_path.open("wb") as handle:
        for row in dataset:
          tokens = np.asarray(encoding.encode_ordinary(row["text"]), dtype=np.uint16)
          if len(tokens):
            tokens.tofile(handle)
            written += len(tokens)
          end_of_text.tofile(handle)
          written += 1
      temporary_path.replace(output_path)
      counts[split] = written
    metadata = {
      "vocab_size": encoding.n_vocab,
      "tokenizer": "gpt2",
      "dataset": "JeanKaddour/minipile",
      "n_train": counts["train"],
      "n_validation": counts["validation"],
      "n_test": counts["test"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return MiniPileSplitStore(path)
