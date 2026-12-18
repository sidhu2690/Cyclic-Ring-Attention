from experiments.theory import run_direct_tying, run_gradient_identity


def test_gradient_identity_in_float64():
  result = run_gradient_identity("results/test_gradient_identity.json")
  assert result["general_upstream_max_error"] < 1e-10
  assert result["cross_entropy_max_error"] < 1e-10
  assert result["training_loop_max_error"] < 1e-10


def test_direct_tying_properties():
  result = run_direct_tying("results/test_direct_tying.json")
  assert result["properties"]["tied_score_is_symmetric"]
  assert result["properties"]["tied_diagonal_is_nonnegative"]
  assert result["properties"]["tied_score_is_psd"]
