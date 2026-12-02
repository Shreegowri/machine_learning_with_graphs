import numpy as np
from scipy import sparse
from correct_smooth.data import Graph
from cs_arrivals.data import build_split, _balanced_order, stratified_panel


def test_future_edges_and_features_cannot_change_training_masks():
    n = 300
    rng = np.random.default_rng(123)
    row, col = rng.integers(0,n,size=(2,1300))
    adj = sparse.csr_matrix((np.ones(len(row)), (row,col)),shape=(n,n))
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data[:] = 1
    graph = Graph(rng.normal(size=(n,4)), np.repeat([0,1,2],[160,85,55]), adj, np.arange(n))
    original = build_split(graph,334)
    # Preserve every old-old edge while deleting all edges incident on arrivals.
    old = np.zeros(n)
    old[original.old] = 1
    x = graph.x.copy()
    x[original.arrival] = np.nan
    altered = Graph(x, graph.y, (sparse.diags(old) @ adj @ sparse.diags(old)).tocsr(), graph.node_ids)
    compared = build_split(altered,334)
    for key in original.train:
        np.testing.assert_array_equal(original.train[key],compared.train[key])
    np.testing.assert_array_equal(original.degree_cutoffs,compared.degree_cutoffs)
    np.testing.assert_array_equal(original.arrival,compared.arrival)
    assert set(graph.y[stratified_panel(original.arrival, graph.y, 3, 334)]) == {0,1,2}


def test_coverage_redistributes_when_degree_groups_have_different_capacities():
    band = np.array([0]*1 + [1]*3 + [3]*8)
    eligible = np.arange(len(band))
    order = _balanced_order(eligible, band, np.random.default_rng(11))
    np.testing.assert_array_equal(np.sort(order),eligible)
    assert set(band[order[:3]]) == {0,1,3}
    assert np.bincount(band[order[:7]],minlength=4).tolist() == [1,3,0,3]
    assert np.all(band[order[7:]] == 3)
