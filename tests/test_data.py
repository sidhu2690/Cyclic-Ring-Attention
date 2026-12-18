import torch

from data import generate_mqar_batch, mqar_accuracy


def test_mqar_batch_marks_only_query_target():
  tokens, targets = generate_mqar_batch(4, 3, 32, seed=0)
  assert tokens.shape == (4, 7)
  assert targets.shape == (4, 7)
  assert (targets != -100).sum().item() == 4
  assert targets[:, 6].min().item() >= 0


def test_mqar_accuracy_masks_non_query_positions():
  logits = torch.tensor(
    [
      [[9.0, 0.0], [0.0, 9.0], [0.0, 9.0]],
      [[0.0, 9.0], [9.0, 0.0], [9.0, 0.0]],
    ]
  )
  targets = torch.tensor([[-100, -100, 1], [-100, -100, 0]])
  assert mqar_accuracy(logits, targets) == 1.0
