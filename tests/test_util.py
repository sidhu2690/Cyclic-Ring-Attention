import pytest

from util import shard_items


def test_shard_items_disjointly_partitions_runs():
  items = list(range(7))
  assert shard_items(items, 0, 2) == [0, 2, 4, 6]
  assert shard_items(items, 1, 2) == [1, 3, 5]


def test_shard_items_validates_bounds():
  with pytest.raises(ValueError):
    shard_items([1], 2, 2)
  with pytest.raises(ValueError):
    shard_items([1], 0, 0)
