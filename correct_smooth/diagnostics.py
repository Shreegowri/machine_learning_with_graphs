"""Evaluation-only graph truth; never imported by training or propagation."""
from __future__ import annotations

import numpy as np
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

DIAGNOSTIC_VERSION = 2


def node_homophily(adjacency, labels):
    edges = adjacency.tocoo()
    same = (labels[edges.row] == labels[edges.col]).astype(float)
    hits = np.bincount(edges.row, weights=same, minlength=len(labels))
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    values = np.full(len(labels), np.nan)
    np.divide(hits, degree, out=values, where=degree > 0)
    return values


def graph_statistics(adjacency, labels, existing_count):
    edges = sparse.triu(adjacency, k=1).tocoo()
    same = labels[edges.row] == labels[edges.col]
    categories = {
        "all": np.ones(len(same), dtype=bool),
        "existing_existing": (edges.row < existing_count) & (edges.col < existing_count),
        "existing_arriving": (edges.row < existing_count) & (edges.col >= existing_count),
        "arriving_arriving": (edges.row >= existing_count) & (edges.col >= existing_count),
    }
    result = {}
    for name, mask in categories.items():
        result[f"{name}_edges"] = int(mask.sum())
        result[f"{name}_homophily"] = float(same[mask].mean()) if mask.any() else None
    h = node_homophily(adjacency, labels)
    for name, values in [("existing_node", h[:existing_count]), ("arriving_node", h[existing_count:])]:
        valid = values[np.isfinite(values)]
        result[f"{name}_homophily_mean"] = float(valid.mean()) if len(valid) else None
    baseline = node_homophily(adjacency[:existing_count, :existing_count], labels[:existing_count])
    valid = baseline[np.isfinite(baseline)]
    result["existing_node_homophily_before"] = float(valid.mean()) if len(valid) else None
    if result["all_homophily"] is not None and result["existing_existing_homophily"] is not None:
        result["all_homophily_change"] = result["all_homophily"] - result["existing_existing_homophily"]
    if len(valid) and result["existing_node_homophily_mean"] is not None:
        result["existing_node_homophily_change"] = result["existing_node_homophily_mean"] - float(valid.mean())
    return result


def node_records(adjacency, labels, original_ids, indices, train_indices,
                 existing_count, base_scores, cs_scores, degree_cutoffs):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    homophily = node_homophily(adjacency, labels)
    labeled_neighbors = np.asarray(adjacency[:, train_indices].sum(axis=1)).ravel()
    existing_neighbors = np.asarray(adjacency[:, :existing_count].sum(axis=1)).ravel()
    _, components = connected_components(adjacency, directed=False)
    reached = np.isin(components, np.unique(components[train_indices]))
    bins = np.searchsorted(degree_cutoffs, degree, side="left")
    base_prediction = base_scores.argmax(axis=1)
    cs_prediction = cs_scores.argmax(axis=1)
    return [{"node_id": int(original_ids[i]), "local_index": int(i), "label": int(labels[i]),
             "degree": int(degree[i]), "degree_group": int(bins[i]),
             "homophily": float(homophily[i]) if np.isfinite(homophily[i]) else None,
             "existing_neighbors": int(existing_neighbors[i]), "labeled_neighbors": int(labeled_neighbors[i]),
             "reaches_training_component": bool(reached[i]), "isolated": bool(degree[i] == 0),
             "base_prediction": int(base_prediction[i]), "cs_prediction": int(cs_prediction[i]),
             "base_error": int(base_prediction[i] != labels[i]), "cs_error": int(cs_prediction[i] != labels[i]),
             "correctness_gain": int(cs_prediction[i] == labels[i]) - int(base_prediction[i] == labels[i])}
            for i in indices]


def subgroup_indices(records):
    indices = np.array([r["local_index"] for r in records], dtype=np.int64)
    groups = {"all": indices}
    for degree in range(4):
        groups[f"degree_q{degree + 1}"] = np.array([r["local_index"] for r in records if r["degree_group"] == degree], dtype=np.int64)
    checks = {
        "zero_existing_neighbors": lambda r: r["existing_neighbors"] == 0,
        "one_existing_neighbor": lambda r: r["existing_neighbors"] == 1,
        "two_to_four_existing_neighbors": lambda r: 2 <= r["existing_neighbors"] <= 4,
        "five_plus_existing_neighbors": lambda r: r["existing_neighbors"] >= 5,
        "has_labeled_neighbor": lambda r: r["labeled_neighbors"] > 0,
        "no_labeled_neighbor": lambda r: r["labeled_neighbors"] == 0,
        "isolated": lambda r: r["isolated"],
        "no_training_component": lambda r: not r["reaches_training_component"],
    }
    for name, check in checks.items():
        groups[name] = np.array([r["local_index"] for r in records if check(r)], dtype=np.int64)
    return groups


def correlations(records):
    results = []
    for group in [None, 0, 1, 2, 3]:
        selected = [r for r in records if r["homophily"] is not None and (group is None or r["degree_group"] == group)]
        for target in ["base_error", "cs_error", "correctness_gain"]:
            x = np.array([r["homophily"] for r in selected])
            y = np.array([r[target] for r in selected])
            rho = float(stats.spearmanr(x, y).statistic) if len(x) > 2 and len(np.unique(x)) > 1 and len(np.unique(y)) > 1 else None
            results.append({"group": "all" if group is None else f"degree_q{group + 1}",
                            "target": target, "n": len(selected), "spearman_rho": rho})
    return results

