from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, eigsh

from .utils import fingerprint


def regularized_spectral(adjacency, dimensions=128, seed=0):
    """Port of the authors' norm_spec.jl, including SCDM axis rotation.

    Compute largest algebraic eigenvectors of D_tau^-1/2 (A + tau/n 11')
    D_tau^-1/2 without forming a dense n-by-n matrix. Adding I as in the
    reference does not change the selected eigenspace.
    """
    n = adjacency.shape[0]
    if not 0 < dimensions < n:
        raise ValueError("Spectral dimensions must be between 1 and n - 1")
    degree = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.float64)
    tau = float(degree.mean())
    if tau == 0:
        return np.zeros((n, dimensions), dtype=np.float32)
    inverse = 1 / np.sqrt(degree + tau)

    def matvec(x):
        z = inverse * x
        return inverse * (adjacency @ z + (tau / n) * z.sum())

    def matmat(x):
        z = inverse[:, None] * x
        return inverse[:, None] * (adjacency @ z + (tau / n) * z.sum(axis=0, keepdims=True))

    operator = LinearOperator((n, n), matvec=matvec, matmat=matmat, dtype=np.float64)
    _, vectors = eigsh(operator, k=dimensions, which="LA", tol=1e-6,
                       ncv=min(n, 2 * dimensions + 1), v0=np.random.default_rng(seed).normal(size=n))
    _, _, pivots = linalg.qr(vectors.T, pivoting=True, mode="economic")
    u, _, vt = linalg.svd(vectors[pivots[:dimensions]].T, full_matrices=False)
    return (vectors @ (u @ vt)).astype(np.float32)


def cached_spectral(graph, data_dir, dimensions=128):
    a = graph.adjacency
    key = fingerprint(a.indptr, a.indices, a.data, dimensions, "regularized_scdm_v1")[:16]
    path = Path(data_dir) / graph.name / f"spectral_{key}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, regularized_spectral(a, dimensions))
    return np.load(path)

