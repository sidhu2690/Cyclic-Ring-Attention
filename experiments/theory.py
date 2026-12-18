import math

import torch
from torch.nn import functional as F

from util import atomic_json, set_seed


def run_sine_chain(output_path, depth=32, steps=8000, seed=0):
  set_seed(seed)
  x = torch.linspace(-math.pi, math.pi, 2000, dtype=torch.float64)
  target = 0.3 * torch.sin(x)
  equal_scales = torch.full((depth,), 0.9, dtype=torch.float64, requires_grad=True)
  unequal_scales = torch.tensor(
    [0.8 + 0.2 * ((index * 17) % 11) / 10.0 for index in range(depth)],
    dtype=torch.float64,
    requires_grad=True,
  )
  frequency_equal = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
  frequency_unequal = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
  optimizer_equal = torch.optim.Adam([equal_scales, frequency_equal], lr=1e-3)
  optimizer_unequal = torch.optim.Adam([unequal_scales, frequency_unequal], lr=1e-3)
  logged_steps = {0, 1, 2, 10, 100, 1000, 4000, 7999}
  equal_logs = []
  unequal_logs = []
  for step in range(steps):
    for scales, frequency, optimizer, logs in [
      (equal_scales, frequency_equal, optimizer_equal, equal_logs),
      (unequal_scales, frequency_unequal, optimizer_unequal, unequal_logs),
    ]:
      optimizer.zero_grad(set_to_none=True)
      prediction = scales.prod() * torch.sin(frequency * x)
      loss = F.mse_loss(prediction, target)
      loss.backward()
      if step in logged_steps:
        logs.append(
          {
            "step": step,
            "loss": loss.item(),
            "scale_gradients": scales.grad.detach().cpu().tolist(),
            "weighted_scale_gradients": (
              scales.detach() * scales.grad.detach()
            ).cpu().tolist(),
            "frequency_gradient": frequency.grad.item(),
            "scale_product": scales.detach().prod().item(),
          }
        )
      optimizer.step()
  equal_gradient_deviation = max(
    max(row["scale_gradients"]) - min(row["scale_gradients"])
    for row in equal_logs
  )
  unequal_weighted_deviation = max(
    max(row["weighted_scale_gradients"]) - min(row["weighted_scale_gradients"])
    for row in unequal_logs
  )
  result = {
    "depth": depth,
    "steps": steps,
    "seed": seed,
    "target": "0.3*sin(x)",
    "points": 2000,
    "dtype": "float64",
    "equal_initialization": equal_logs,
    "unequal_initialization": unequal_logs,
    "equal_gradient_deviation": equal_gradient_deviation,
    "unequal_weighted_gradient_deviation": unequal_weighted_deviation,
  }
  atomic_json(output_path, result)
  return result


def _matrix_identity_check(seed):
  set_seed(seed)
  dtype = torch.float64
  x = torch.randn(7, 5, dtype=dtype, requires_grad=True)
  query = torch.randn(5, 3, dtype=dtype, requires_grad=True)
  key = torch.randn(5, 3, dtype=dtype, requires_grad=True)
  scale = 0.37
  scores = scale * x @ query @ key.T @ x.T
  upstream = torch.randn_like(scores)
  gradient_query, gradient_key = torch.autograd.grad(
    (scores * upstream).sum(), (query, key), retain_graph=True
  )
  left = query.T @ gradient_query
  right = gradient_key.T @ key
  return float((left - right).abs().max().item())


def _cross_entropy_identity_check(seed):
  set_seed(seed)
  dtype = torch.float64
  x = torch.randn(6, 4, dtype=dtype, requires_grad=True)
  query = torch.randn(4, 3, dtype=dtype, requires_grad=True)
  key = torch.randn(4, 3, dtype=dtype, requires_grad=True)
  scores = 0.21 * x @ query @ key.T @ x.T
  labels = torch.tensor([0, 1, 2, 0, 2, 1], dtype=torch.long)
  loss = F.cross_entropy(scores, labels)
  gradient_query, gradient_key = torch.autograd.grad(loss, (query, key))
  left = query.T @ gradient_query
  right = gradient_key.T @ key
  return float((left - right).abs().max().item())


def run_gradient_identity(output_path, seed=0):
  set_seed(seed)
  general_error = max(_matrix_identity_check(seed + 7 + index) for index in range(20))
  cross_entropy_error = max(
    _cross_entropy_identity_check(seed + 11 + index) for index in range(20)
  )
  training_errors = []
  dtype = torch.float64
  x = torch.randn(8, 5, dtype=dtype)
  query = torch.randn(5, 3, dtype=dtype, requires_grad=True)
  key = torch.randn(5, 3, dtype=dtype, requires_grad=True)
  optimizer = torch.optim.Adam([query, key], lr=1e-3)
  for step in range(10):
    optimizer.zero_grad(set_to_none=True)
    scores = 0.3 * x @ query @ key.T @ x.T
    labels = torch.arange(8) % scores.shape[1]
    loss = F.cross_entropy(scores, labels)
    loss.backward()
    left = query.T @ query.grad
    right = key.grad.T @ key
    training_errors.append(float((left - right).abs().max().item()))
    optimizer.step()
  result = {
    "dtype": "float64",
    "identity": "W_Q^T G_WQ = G_WK^T W_K",
    "general_upstream_max_error": general_error,
    "cross_entropy_max_error": cross_entropy_error,
    "training_loop_max_error": max(training_errors),
    "training_loop_errors": training_errors,
  }
  atomic_json(output_path, result)
  return result


def run_direct_tying(output_path, seed=0):
  set_seed(seed)
  x = torch.randn(40, 12, dtype=torch.float64)
  weights = torch.randn(12, 7, dtype=torch.float64)
  scores = x @ weights @ weights.T @ x.T
  symmetry_error = float((scores - scores.T).abs().max().item())
  diagonal = torch.diagonal(scores)
  minimum_diagonal = float(diagonal.min().item())
  eigenvalues = torch.linalg.eigvalsh(0.5 * (scores + scores.T))
  minimum_eigenvalue = float(eigenvalues.min().item())
  bridge = torch.zeros(7, 7, dtype=torch.float64)
  for index in range(0, 7, 2):
    if index + 1 < 7:
      bridge[index, index + 1] = 1.0
      bridge[index + 1, index] = -1.0
  bridge_scores = x @ weights @ bridge @ weights.T @ x.T
  bridge_asymmetry = float((bridge_scores - bridge_scores.T).abs().max().item())
  bridge_minimum_diagonal = float(torch.diagonal(bridge_scores).min().item())
  result = {
    "symmetry_error": symmetry_error,
    "minimum_tied_diagonal": minimum_diagonal,
    "minimum_tied_eigenvalue": minimum_eigenvalue,
    "skew_bridge_asymmetry_signal": bridge_asymmetry,
    "skew_bridge_minimum_diagonal": bridge_minimum_diagonal,
    "properties": {
      "tied_score_is_symmetric": symmetry_error < 1e-10,
      "tied_diagonal_is_nonnegative": minimum_diagonal >= -1e-10,
      "tied_score_is_psd": minimum_eigenvalue >= -1e-10,
      "skew_bridge_escapes_psd_form": bridge_asymmetry > 1e-8,
    },
  }
  atomic_json(output_path, result)
  return result
