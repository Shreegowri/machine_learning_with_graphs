"""Community membership on the existing graph."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def _csr(adjacency):
    matrix = sparse.csr_matrix(adjacency, copy=False)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Adjacency must be square")
    return matrix


def fit_communities(old_adjacency, seed=0):
    """Fit label-blind Louvain once, with a documented components fallback."""
    old_adjacency = _csr(old_adjacency)
    n = old_adjacency.shape[0]
    if not n:
        return np.empty(0, dtype=np.int64), {"method": "empty", "communities": 0, "seed": seed}
    if not old_adjacency.nnz:
        return np.arange(n, dtype=np.int64), {"method": "isolated_nodes", "communities": n, "seed": seed}
    try:
        import networkx as nx
        graph = nx.from_scipy_sparse_array(old_adjacency)
        groups = nx.community.louvain_communities(graph, seed=seed, weight=None, resolution=1.0)
        # Stable IDs make saved tables comparable on repeated runs.
        groups = sorted((sorted(group) for group in groups), key=lambda group: group[0])
        membership = np.empty(n, dtype=np.int64)
        for community, nodes in enumerate(groups):
            membership[nodes] = community
        metadata = {"method": "networkx_louvain", "version": nx.__version__,
                    "resolution": 1.0, "seed": int(seed), "communities": len(groups),
                    "fit_graph": "existing_only", "uses_labels": False}
    except (ImportError, AttributeError) as error:
        count, membership = connected_components(old_adjacency, directed=False)
        metadata = {"method": "connected_components_fallback", "seed": int(seed),
                    "communities": int(count), "fallback_reason": type(error).__name__,
                    "fit_graph": "existing_only", "uses_labels": False}
    return membership, metadata
