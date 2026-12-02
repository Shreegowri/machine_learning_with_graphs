"""Class-controlled retrospective sampling on the existing induced graph.

All public node indices refer to row positions in the graph. Masks, orders,
and class quotas can be regenerated from one seed and the pinned dataset.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import loadmat

from correct_smooth.data import Graph


ROOT = Path(__file__).resolve().parent
BUDGETS = (10, 20, 30, 40, 50, 60)
POLICIES = ("random", "degree_weighted", "degree_coverage")
DATASETS = ("Cora", "PubMed", "AmazonPhoto", "RomanEmpire", "AmazonRatings", "Rice31")
RICE_SHA256 = "ec7e4b35c6db6a23ca55e5a30bfe1b899c0b5c97e1b5a9abf16f3b8aa08c2537"


def load_graph(name, data_dir=None):
    if name not in DATASETS:
        raise ValueError(f"Unknown study dataset {name!r}")
    data_dir = Path(data_dir) if data_dir is not None else ROOT.parent / "data"
    if name != "Rice31":
        from .graph_support.selection_diagnostics import load_cached_graph
        return load_cached_graph(name, data_dir)
    path = data_dir / name / "Rice31.mat"
    if hashlib.sha256(path.read_bytes()).hexdigest() != RICE_SHA256:
        raise ValueError("Rice31.mat does not match the pinned Facebook100 source")
    data = loadmat(path, spmatrix=True)
    attributes = data["local_info"].astype(np.int64)
    # One historical undergraduate cohort per target year in 2006..2009.
    # Residence is a group annotation used only for evaluation. All five
    # retained input/target/annotation objects are stated in DATASETS.md.
    original_ids = np.flatnonzero(np.isin(attributes[:, 5], [2006, 2007, 2008, 2009]))
    attrs = attributes[original_ids]
    target = attrs[:, 5] - 2006
    x = np.zeros((len(attrs), 512), dtype=np.float32)
    for slot, column in enumerate((2, 3)):  # primary/secondary major; 0 = missing
        codes = attrs[:, column]
        if np.any((codes < 0) | (codes >= 256)):
            raise ValueError("A major lies outside the fixed 256-code vocabulary")
        x[np.arange(len(attrs)), slot * 256 + codes] = 1
    adj = sparse.csr_matrix(data["A"][original_ids][:, original_ids], dtype=np.float32)
    adj = adj.maximum(adj.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data[:] = 1
    adj.sort_indices()
    graph = Graph(x, target, adj, original_ids, name)
    graph.observed_community = np.where(attrs[:, 4] > 0, attrs[:, 4], -1)
    return graph


def _rounded(n, percent):
    return (n * percent + 50) // 100


def _allocation(counts, total, minimum, maximum, rng):
    """Integer projection onto a capped proportional allocation, exact total."""
    counts = np.asarray(counts, dtype=np.int64)
    lower = np.broadcast_to(minimum, counts.shape)
    upper = np.broadcast_to(maximum, counts.shape)
    if np.any(lower > upper) or not lower.sum() <= total <= upper.sum():
        raise ValueError(f"Cannot allocate {total} with bounds {lower} and {upper}")
    ideal = counts.astype(float) * (total / counts.sum())
    selected = np.clip(np.floor(ideal).astype(int), lower, upper)
    priority = rng.permutation(len(counts))
    for extra in (1, -1):
        while extra * (total - selected.sum()) > 0:
            eligible = selected < upper if extra == 1 else selected > lower
            gap = np.where(eligible, extra * (ideal - selected), -np.inf)
            selected[priority[np.argmax(gap[priority])]] += extra
    return selected


def _rng(seed, stage, label=0):
    return np.random.default_rng(np.random.SeedSequence([int(seed), stage, int(label)]))


def _balanced_order(ids, bands, rng):
    """Cycle through nonempty degree bands; randomize ties and within-band order."""
    items = [rng.permutation(ids[bands == k]) for k in range(4)]
    tie_order = rng.permutation(4)
    # Round index handles capacity redistribution without per-node Python loops.
    values = np.concatenate([items[k] for k in tie_order])
    rounds = np.concatenate([np.arange(len(items[k])) for k in tie_order])
    return values[np.argsort(rounds, kind="stable")]


@dataclass
class Split:
    old: np.ndarray
    arrival: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    candidates: np.ndarray
    train: dict
    quotas: dict
    degree_cutoffs: np.ndarray


def build_split(graph, seed):
    y = graph.y
    counts = np.bincount(y, minlength=graph.classes)
    if counts.min() < 4:
        raise ValueError("A class is too small for train, validation, existing test and arrival")
    n_arrival = _rounded(graph.n, 20)
    n_old = graph.n - n_arrival
    n_val = n_test = _rounded(n_old, 10)
    arrival_quota = _allocation(counts, n_arrival, 1, counts - 3, _rng(seed, 1))
    old_counts = counts - arrival_quota
    val_quota = _allocation(old_counts, n_val, 1, old_counts - 2, _rng(seed, 2))
    test_quota = _allocation(old_counts, n_test, 1, old_counts - val_quota - 1, _rng(seed, 3))
    candidate_counts = old_counts - val_quota - test_quota
    grouped = [[], [], [], []]
    for cls in range(graph.classes):
        ids = _rng(seed, 4, cls).permutation(np.flatnonzero(y == cls))
        cuts = np.cumsum([arrival_quota[cls], val_quota[cls], test_quota[cls]])
        for dst, part in zip(grouped, np.split(ids, cuts)):
            dst.append(part)
    arrival, validation, test, candidates = [np.sort(np.concatenate(p)) for p in grouped]
    old = np.sort(np.concatenate((validation, test, candidates)))
    induced = graph.adjacency[old][:, old].tocsr()
    degree = np.diff(induced.indptr)
    cutoffs = np.quantile(degree, [.25, .5, .75])
    candidate_degree = degree[np.searchsorted(old, candidates)]
    bands = np.searchsorted(cutoffs, candidate_degree, side="left")
    by_class = {}
    for cls in range(graph.classes):
        mask = y[candidates] == cls
        eligible = candidates[mask]
        by_class[cls, "random"] = _rng(seed, 10, cls).permutation(eligible)
        keys = _rng(seed, 11, cls).exponential(size=len(eligible)) / (1 + candidate_degree[mask])
        by_class[cls, "degree_weighted"] = eligible[np.argsort(keys, kind="stable")]
        by_class[cls, "degree_coverage"] = _balanced_order(eligible, bands[mask], _rng(seed, 12, cls))
    quotas, train = {}, {}
    previous = np.ones(graph.classes, dtype=int)
    for budget in BUDGETS:
        quota = _allocation(candidate_counts, _rounded(n_old, budget), previous, candidate_counts,
                            _rng(seed, 13, budget))
        quotas[budget] = quota
        for policy in POLICIES:
            parts = [by_class[cls, policy][:quota[cls]] for cls in range(graph.classes)]
            train[budget, policy] = np.sort(np.concatenate(parts))
        previous = quota
    return Split(old, arrival, validation, test, candidates, train, quotas, cutoffs)


def stratified_panel(ids, labels, size, seed):
    """Paired uniformly sampled arrival panel within each observed class.

    Coverage of classes applies to the pooled panel. An individual singleton
    cannot by definition contain several classes. Labels are for mask design.
    """
    ids = np.asarray(ids)
    target = np.asarray(labels)[ids]
    classes, counts = np.unique(target, return_counts=True)
    size = min(size, len(ids))
    quota = _allocation(counts, size, 1, counts, _rng(seed, 24))
    panel = np.concatenate([_rng(seed, 25, j).choice(ids[target == cls], size=k, replace=False)
                            for j, (cls, k) in enumerate(zip(classes, quota))])
    return _rng(seed, 26).permutation(panel)
