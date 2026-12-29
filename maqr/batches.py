"""Unmodified batch generator and scoring function from commit e1870b6, data.py."""

import numpy as np
import torch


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
