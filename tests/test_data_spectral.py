import numpy as np
from scipy import sparse

from correct_smooth.data import assert_partition, base_split, canonical_adjacency
from correct_smooth.spectral import regularized_spectral


def test_splits_disjoint_reproducible_dense():
    parts = base_split(2708, 17)
    assert_partition(parts, 2708)
    assert len(parts["train"]) == int(.6 * 2708)
    for name, values in parts.items():
        np.testing.assert_array_equal(values, base_split(2708, 17)[name])
    assert not np.array_equal(parts["train"], base_split(2708, 18)["train"])


def test_graph_cleaning():
    a = canonical_adjacency(np.array([[0, 0, 1, 2], [1, 1, 0, 2]]), 4)
    assert a.nnz == 2
    assert not a.diagonal().any()
    assert (a != a.T).nnz == 0


def test_spectral_matches_dense_eigenspace():
    rng = np.random.default_rng(10)
    a = (rng.random((18, 18)) > .75).astype(np.float32)
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0)
    degree = a.sum(axis=1)
    tau = degree.mean()
    inv = 1 / np.sqrt(degree + tau)
    dense = inv[:, None] * (a + tau / len(a)) * inv[None, :]
    _, eigenvectors = np.linalg.eigh(dense)
    v = eigenvectors[:, -4:]
    actual = regularized_spectral(sparse.csr_matrix(a), 4)
    np.testing.assert_allclose(actual @ actual.T, v @ v.T, atol=2e-6)
    np.testing.assert_allclose(actual.T @ actual, np.eye(4), atol=2e-6)

