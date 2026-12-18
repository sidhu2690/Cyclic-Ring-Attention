from pathlib import Path

from torch.utils.data import Subset

from data import ALPHABET, CharacterDataset, build_character_corpus
from experiments.common import train_language_model
from model import TransformerModel
from util import atomic_json, read_json, set_seed, shard_items


RESULT_VERSION = 2


def _saved_result(path, config):
  if not path.exists():
    return None
  saved = read_json(path)
  if saved.get("protocol_version") != RESULT_VERSION:
    return None
  return saved if saved.get("config") == config else None


def run_character_language_model(
  output_path,
  device,
  cache_path,
  steps=2500,
  shard_index=0,
  shard_count=None,
):
  output_path = Path(output_path)
  corpus = build_character_corpus(Path(cache_path), target_bytes=276 * 1024)
  dataset = CharacterDataset(corpus, sequence_length=64, alphabet=ALPHABET)
  split = int(len(dataset) * 0.95)
  train_dataset = Subset(dataset, range(split))
  validation_dataset = Subset(dataset, range(split, len(dataset)))
  configurations = [
    ("pair", 16, 512),
    ("cyclic", 16, 512),
    ("fast", 16, 512),
    ("cyclic_ff600", 16, 600),
    ("pair", 32, 512),
    ("cyclic", 32, 512),
    ("fast", 32, 512),
  ]
  runs = [
    (attention_type, n_heads, d_ff, seed)
    for attention_type, n_heads, d_ff in configurations
    for seed in [0, 1, 2]
  ]
  results = []
  for attention_type, n_heads, d_ff, seed in shard_items(
    runs, shard_index, shard_count
  ):
    config = {
      "attention_type": attention_type,
      "n_heads": n_heads,
      "d_model": 256,
      "d_ff": d_ff,
      "seed": seed,
      "corpus_bytes": len(corpus.encode("utf-8")),
      "alphabet_size": len(ALPHABET),
      "position_encoding": "rope",
    }
    result_path = output_path.parent / (
      f"char_lm_{attention_type}_h{n_heads}_seed{seed}.json"
    )
    saved = _saved_result(result_path, config)
    if saved is not None:
      results.append(saved)
      continue
    set_seed(seed)
    model = TransformerModel(
      vocab_size=len(ALPHABET),
      d_model=256,
      n_layers=2,
      n_heads=n_heads,
      d_ff=d_ff,
      max_sequence=64,
      attention_type=attention_type.replace("_ff600", ""),
      causal=True,
      tie_output=True,
      position_encoding="rope",
    )
    result = train_language_model(
      model,
      train_dataset,
      validation_dataset,
      device,
      steps=steps,
      batch_size=32,
      learning_rate=7e-4,
      seed=seed,
      eval_every=500,
    )
    result["config"] = config
    result["protocol_version"] = RESULT_VERSION
    atomic_json(result_path, result)
    results.append(result)
  atomic_json(output_path, {"protocol_version": RESULT_VERSION, "runs": results})
  return results
