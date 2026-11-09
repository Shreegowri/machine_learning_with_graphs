import numpy as np
import pytest
import torch
from scipy import sparse
from torch_geometric.nn.models import CorrectAndSmooth

from correct_smooth.propagation import correct, diffuse, normalize, smooth, tune_postprocessing


def example():
    # Disconnected singleton exercises zero mass and isolated-node normalization.
    a = sparse.csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32))
    p = np.array([[.6, .4], [.3, .7], [.7, .3], [.2, .8]], dtype=np.float32)
    return a, p, np.array([0, 2]), np.array([0, 1])


@pytest.mark.parametrize("method", ["autoscale", "fixed"])
def test_matches_pyg_reference(method):
    a, p, indices, labels = example()
    op = normalize(a, "row" if method == "fixed" else "symmetric")
    coo = op.tocoo()
    # PyG uses source -> target; sparse multiplication uses row=target.
    edges = torch.tensor(np.stack([coo.col, coo.row]), dtype=torch.long)
    weights = torch.tensor(coo.data)
    reference = CorrectAndSmooth(12, .8, 12, .6, autoscale=method == "autoscale", scale=5)
    expected = reference.correct(torch.tensor(p), torch.tensor(labels), torch.tensor(indices), edges, weights).numpy()
    actual = correct(p, indices, labels, op, .8, 12, method, 5)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    sym = normalize(a).tocoo()
    expected_s = reference.smooth(torch.tensor(actual), torch.tensor(labels), torch.tensor(indices),
                                  torch.tensor(np.stack([sym.col, sym.row]), dtype=torch.long), torch.tensor(sym.data)).numpy()
    np.testing.assert_allclose(smooth(actual, indices, labels, normalize(a), .6, 12), expected_s, atol=2e-6)


def test_dense_reference_and_zero_residual():
    a, p, indices, labels = example()
    op = normalize(a)
    expected = p.copy()
    for _ in range(7):
        expected = .8 * (op.toarray() @ expected) + .2 * p
    np.testing.assert_allclose(diffuse(op, p, .8, 7), expected, atol=1e-6)
    p[indices] = np.eye(2)[labels]
    result = correct(p, indices, labels, op)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, p)


def test_tuning_outputs_match_individual_execution():
    a, p, indices, labels = example()
    results = tune_postprocessing(p, a, indices, labels, np.array([1]), np.array([0]), [.5, .9], [1, 5], 5)
    for method in ["autoscale", "fixed"]:
        entry = results[f"cs_{method}"]
        params = entry["parameters"]
        c = correct(p, indices, labels, normalize(a, "row" if method == "fixed" else "symmetric"),
                    params["correction_alpha"], 5, method, params["scale"])
        s = smooth(c, indices, labels, normalize(a), params["smoothing_alpha"], 5)
        np.testing.assert_allclose(s, entry["scores"], atol=1e-6)


def test_normalization_isolated_node_and_input_not_mutated():
    a, p, indices, labels = example()
    original = p.copy()
    for mode in ["symmetric", "row", "column"]:
        assert np.isfinite(normalize(a, mode).data).all()
    smooth(p, indices, labels, normalize(a))
    correct(p, indices, labels, normalize(a))
    np.testing.assert_array_equal(p, original)


def test_subnormal_residual_scale_is_finite_without_overflow_warning():
    operator = sparse.csr_matrix(np.array([[1, 0], [1e-40, 0]], dtype=np.float32))
    p = np.array([[.5, .5], [.3, .7]], dtype=np.float32)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = correct(p, np.array([0]), np.array([0]), operator, .9, 1)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[1], p[1])

