from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .utils import fingerprint, write_json


@dataclass
class Graph:
    x: np.ndarray
    y: np.ndarray
    adjacency: sparse.csr_matrix
    node_ids: np.ndarray
    name: str = "toy"

    @property
    def n(self):
        return len(self.node_ids)

    @property
    def classes(self):
        return int(self.y.max()) + 1

    @property
    def degree(self):
        return np.asarray(self.adjacency.sum(axis=1)).ravel()

    @property
    def digest(self):
        a = self.adjacency
        return fingerprint(self.x, self.y, self.node_ids, a.indptr, a.indices, a.data)

    def induced(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        return Graph(self.x[indices].copy(), self.y[indices].copy(),
                     self.adjacency[indices][:, indices].tocsr(), self.node_ids[indices].copy(), self.name)


def canonical_adjacency(edge_index, n):
    edges = np.asarray(edge_index)
    a = sparse.coo_matrix((np.ones(edges.shape[1], dtype=np.float32), (edges[0], edges[1])), shape=(n, n)).tocsr()
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1
    a.sort_indices()
    return a


def load_graph(name, data_dir="data"):
    if name not in {"Cora", "PubMed"}:
        raise ValueError(f"Unsupported dataset: {name}")
    if Path(data_dir).resolve() == Path(__file__).resolve().parents[1] / "data":
        # The transductive reproduction and arrival study share the bundled inputs.
        from cs_arrivals.prepare import prepare_bundled
        return prepare_bundled(name)
    from torch_geometric.datasets import Planetoid
    root = Path(data_dir) / name
    data = Planetoid(str(root), name=name)[0]
    graph = Graph(data.x.numpy().astype(np.float32), data.y.numpy().astype(np.int64),
                  canonical_adjacency(data.edge_index.numpy(), data.num_nodes),
                  np.arange(data.num_nodes), name)
    write_json(root / "provenance.json", {
        "loader": "torch_geometric.datasets.Planetoid", "name": name,
        "nodes": graph.n, "features": graph.x.shape[1], "classes": graph.classes,
        "directed_storage_entries": graph.adjacency.nnz,
        "unique_undirected_edges": graph.adjacency.nnz // 2,
        "preprocessing": "binary undirected union; coalesce duplicates; remove self loops; raw node features unchanged",
        "split": "public masks ignored; project masks saved per seed",
        "sha256": graph.digest,
        "raw_files": {p.name: __import__('hashlib').sha256(p.read_bytes()).hexdigest() for p in sorted((root / name / 'raw').glob('*')) if p.is_file()},
    })
    return graph


def base_split(n, seed):
    permutation = np.random.default_rng(seed).permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    return {"train": np.sort(permutation[:a]), "validation": np.sort(permutation[a:b]), "test": np.sort(permutation[b:])}


def assert_partition(parts, n):
    combined = np.concatenate(list(parts.values()))
    if len(combined) != n or not np.array_equal(np.sort(combined), np.arange(n)):
        raise ValueError("Node masks must form an exhaustive, disjoint partition")

