"""Construct graph visibility and class-controlled label-selection benchmarks."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def allocate_quotas(counts, budget):
    counts = np.asarray(counts, dtype=np.int64)
    if budget < 0 or budget > counts.sum():
        raise ValueError("Label/sample budget exceeds eligible population")
    if not counts.sum():
        return np.zeros_like(counts)
    ideal = budget * counts / counts.sum()
    quotas = np.floor(ideal).astype(np.int64)
    order = np.argsort(-(ideal - quotas), kind="stable")
    for index in order[:budget - int(quotas.sum())]:
        quotas[index] += 1
    return quotas


def stratified_sample(indices, labels, count, rng):
    indices = np.asarray(indices, dtype=np.int64)
    classes = int(labels.max()) + 1
    quotas = allocate_quotas(np.bincount(labels[indices], minlength=classes), count)
    return np.sort(np.concatenate([rng.choice(indices[labels[indices] == c], int(q), replace=False)
                                    for c, q in enumerate(quotas)]))


def arrival_partition(graph, seed, config):
    rng = np.random.default_rng(seed + 104729)
    all_indices = np.arange(graph.n)
    arriving = stratified_sample(all_indices, graph.y, round(config["arrival_fraction"] * graph.n), rng)
    existing = np.setdiff1d(all_indices, arriving)
    old_labels = graph.y[existing]
    old_indices = np.arange(len(existing))
    validation = stratified_sample(old_indices, old_labels, round(config["validation_fraction_existing"] * len(existing)), rng)
    remaining = np.setdiff1d(old_indices, validation)
    test = stratified_sample(remaining, old_labels, round(config["test_fraction_existing"] * len(existing)), rng)
    candidates = np.setdiff1d(remaining, test)
    budget = round(config["label_fraction_existing"] * len(existing))
    quotas = allocate_quotas(np.bincount(old_labels[candidates], minlength=graph.classes), budget)
    query = stratified_sample(np.arange(len(arriving)), graph.y[arriving], min(config["query_count"], len(arriving)), rng)
    return {"existing": existing, "arriving": arriving, "validation": validation,
            "test": test, "candidates": candidates, "quotas": quotas, "query": query}


def coverage_sample(nodes, degrees, count, rng):
    # Seeded random permutation before stable sort randomizes degree ties.
    shuffled = rng.permutation(nodes)
    ordered = shuffled[np.argsort(degrees[shuffled], kind="stable")]
    bins = np.array_split(ordered, 4)
    allocations = np.zeros(4, dtype=int)
    remaining = count
    while remaining:
        eligible = np.flatnonzero(allocations < np.array([len(b) for b in bins]))
        if not len(eligible):
            raise ValueError("Degree-coverage quota exceeds available nodes")
        for group in eligible:
            allocations[group] += 1
            remaining -= 1
            if remaining == 0:
                break
    return np.concatenate([rng.choice(group, allocations[j], replace=False) for j, group in enumerate(bins)])


def select_labels(labels, degrees, candidates, quotas, policy, seed):
    rng = np.random.default_rng(seed + 130363)
    selected = []
    for c, quota in enumerate(quotas):
        nodes = candidates[labels[candidates] == c]
        if policy == "random":
            choice = rng.choice(nodes, int(quota), replace=False)
        elif policy == "degree_weighted":
            weights = degrees[nodes].astype(float) + 1
            choice = rng.choice(nodes, int(quota), replace=False, p=weights / weights.sum())
        elif policy == "degree_coverage":
            choice = coverage_sample(nodes, degrees, int(quota), rng)
        else:
            raise ValueError(f"Unknown selection policy: {policy}")
        selected.append(choice)
    return np.sort(np.concatenate(selected)).astype(np.int64)


def edge_blocks(graph, existing, arriving, seed, retention):
    if not 0 <= retention <= 1:
        raise ValueError("Edge retention must be in [0, 1]")
    old = graph.adjacency[existing][:, existing].tocsr()
    cross = graph.adjacency[existing][:, arriving].tocsr()
    # Each cross edge is represented once; shared uniforms give nested retention.
    keep = np.random.default_rng(seed + 155921).random(cross.nnz) < retention
    cross.data *= keep
    cross.eliminate_zeros()
    new = graph.adjacency[arriving][:, arriving].tocsr()
    return old, cross, new


def episode_graph(old, cross, new, indices, allow_arriving_edges):
    indices = np.asarray(indices, dtype=np.int64)
    links = cross[:, indices]
    internal = new[indices][:, indices] if allow_arriving_edges else sparse.csr_matrix((len(indices), len(indices)), dtype=np.float32)
    return sparse.bmat([[old, links], [links.T, internal]], format="csr", dtype=np.float32)

