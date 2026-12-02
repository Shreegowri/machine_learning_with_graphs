"""Seed reachability in an arrival episode."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def _seed_reach(old_components, train, cross_rows, peers):
    """Exact reachability after contracting each existing connected component."""
    m = cross_rows.shape[0]
    if not cross_rows.nnz or not len(train):
        return np.zeros(m, dtype=bool)
    component_count = int(old_components.max()) + 1
    links = cross_rows.tocoo()
    old_end = old_components[links.col]
    new_end = component_count + links.row
    peer_edges = peers.tocoo()
    row = np.concatenate([old_end, new_end, component_count + peer_edges.row])
    col = np.concatenate([new_end, old_end, component_count + peer_edges.col])
    contracted = sparse.csr_matrix((np.ones(len(row), dtype=np.float32), (row, col)),
                                  shape=(component_count + m, component_count + m))
    _, memberships = connected_components(contracted, directed=False)
    seed_components = memberships[np.unique(old_components[train])]
    return np.isin(memberships[component_count:], seed_components)
