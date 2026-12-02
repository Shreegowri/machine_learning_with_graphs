"""Read the prepared graph and verify its node, feature and edge fingerprint."""
from pathlib import Path

import numpy as np
from correct_smooth.data import Graph, canonical_adjacency
from correct_smooth.utils import read_json


def load_cached_graph(name, data_dir):
    """Read a previously prepared PyG cache without invoking a dataset loader."""
    from torch_geometric.data import InMemoryDataset

    directory = Path(data_dir) / name
    paths = list(directory.glob("*/processed/data.pt"))
    if len(paths) != 1:
        raise ValueError(f"Expected one prepared data.pt cache for {name}; found {len(paths)}")
    holder = InMemoryDataset()
    holder.load(str(paths[0]))
    data = holder.get(0)
    x = data.x.detach().cpu().numpy().astype(np.float32)
    y = data.y.detach().cpu().numpy().reshape(-1).astype(np.int64)
    graph = Graph(x, y, canonical_adjacency(data.edge_index.detach().cpu().numpy(), len(y)), np.arange(len(y)), name)
    if graph.digest != read_json(directory / "provenance.json")["graph_sha256"]:
        raise ValueError(f"Cached graph differs from recorded provenance: {name}")
    return graph
