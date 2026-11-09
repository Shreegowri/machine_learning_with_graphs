import numpy as np
import pytest
from scipy import sparse

from correct_smooth.data import Graph
from correct_smooth.diagnostics import graph_statistics, node_homophily, node_records
from correct_smooth.protocols import allocate_quotas, arrival_partition, edge_blocks, episode_graph, select_labels
from correct_smooth.propagation import predict_cs


def fixture_graph():
    rng = np.random.default_rng(42)
    a = (rng.random((120, 120)) < .05).astype(np.float32)
    a = np.maximum(a, a.T)
    np.fill_diagonal(a, 0)
    return Graph(rng.normal(size=(120, 6)).astype(np.float32), np.arange(120) % 3,
                 sparse.csr_matrix(a), np.arange(120), "Cora")


def settings():
    return dict(arrival_fraction=.2, label_fraction_existing=.6,
                validation_fraction_existing=.1, test_fraction_existing=.1, query_count=15)


def test_arrival_partition_and_policy_budgets():
    graph = fixture_graph()
    part = arrival_partition(graph, 7, settings())
    old = graph.induced(part["existing"])
    assert not np.intersect1d(part["existing"], part["arriving"]).size
    assert len(part["arriving"]) + old.n == graph.n
    assert not np.intersect1d(part["validation"], part["test"]).size
    for policy in ["random", "degree_weighted", "degree_coverage"]:
        selected = select_labels(old.y, old.degree, part["candidates"], part["quotas"], policy, 7)
        assert len(selected) == round(.6 * old.n)
        assert len(np.unique(selected)) == len(selected)
        np.testing.assert_array_equal(np.bincount(old.y[selected], minlength=3), part["quotas"])
        assert not np.intersect1d(selected, np.concatenate([part["validation"], part["test"]])).size
        np.testing.assert_array_equal(selected, select_labels(old.y, old.degree, part["candidates"], part["quotas"], policy, 7))


def test_hidden_nodes_do_not_change_observed_preprocessing_or_selection():
    graph = fixture_graph()
    part = arrival_partition(graph, 2, settings())
    old = graph.induced(part["existing"])
    changed_x = graph.x.copy()
    changed_x[part["arriving"]] = 999
    changed_a = graph.adjacency.toarray()
    changed_a[part["arriving"], :] = 1
    changed_a[:, part["arriving"]] = 1
    np.fill_diagonal(changed_a, 0)
    changed = Graph(changed_x, graph.y, sparse.csr_matrix(changed_a), graph.node_ids).induced(part["existing"])
    assert changed.digest == old.digest
    for policy in ["random", "degree_weighted", "degree_coverage"]:
        np.testing.assert_array_equal(
            select_labels(old.y, old.degree, part["candidates"], part["quotas"], policy, 2),
            select_labels(changed.y, changed.degree, part["candidates"], part["quotas"], policy, 2))


def test_visibility_edges_and_nested_retention():
    graph = fixture_graph()
    part = arrival_partition(graph, 3, settings())
    old, cross, new = edge_blocks(graph, part["existing"], part["arriving"], 3, 1)
    low = edge_blocks(graph, part["existing"], part["arriving"], 3, .25)
    zero = edge_blocks(graph, part["existing"], part["arriving"], 3, 0)
    assert not zero[1].nnz
    assert low[1].nnz <= cross.nnz
    assert (low[1] - low[1].multiply(cross)).nnz == 0
    n = old.shape[0]
    for allow in [False, True]:
        batch = episode_graph(old, cross, new, np.arange(len(part["arriving"])), allow)
        assert (batch[:n, :n] != old).nnz == 0
        assert (batch != batch.T).nnz == 0
        assert batch[n:, n:].nnz == (new.nnz if allow else 0)
        single = episode_graph(old, cross, new, [0], allow)
        assert single.shape == (n + 1, n + 1)
        assert single[n, n] == 0


def test_isolated_singleton_optimization_exact():
    old = sparse.csr_matrix(np.array([[0, 1], [1, 0]], dtype=np.float32))
    full = sparse.block_diag([old, sparse.csr_matrix((1, 1), dtype=np.float32)], format="csr")
    p = np.array([[.7, .3], [.4, .6], [.2, .8]], dtype=np.float32)
    params = dict(method="autoscale", correction_alpha=.9, smoothing_alpha=.8, steps=10, scale=1.)
    old_scores = predict_cs(p[:2], np.array([0]), np.array([0]), old, params)
    actual = predict_cs(p, np.array([0]), np.array([0]), full, params)
    np.testing.assert_allclose(actual, np.concatenate([old_scores, .2 * p[[2]]]), atol=1e-6)


def test_homophily_known_graph_and_edge_partitions():
    a = sparse.csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32))
    labels = np.array([0, 0, 1, 1])
    np.testing.assert_allclose(node_homophily(a, labels)[:3], [1., .5, 0.])
    assert np.isnan(node_homophily(a, labels)[3])
    result = graph_statistics(a, labels, 2)
    assert result["all_homophily"] == .5
    assert result["existing_existing_homophily"] == 1
    assert result["existing_arriving_homophily"] == 0
    assert result["arriving_arriving_homophily"] is None


def test_infeasible_quota_rejected():
    with pytest.raises(ValueError):
        allocate_quotas([2, 3], 6)


def test_degree_cutoff_ties_belong_to_lower_group():
    a = sparse.csr_matrix(np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32))
    labels = np.array([0, 0, 1])
    p = np.eye(2, dtype=np.float32)[labels]
    records = node_records(a, labels, np.arange(3), np.arange(3), np.array([0]), 3, p, p, np.array([1, 1, 2]))
    assert [r["degree_group"] for r in records] == [0, 2, 0]


