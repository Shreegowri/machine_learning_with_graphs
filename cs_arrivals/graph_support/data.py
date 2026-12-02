"""PyG adapters for the five node-classification benchmarks."""


def _load_pyg_dataset(name, root):
    from torch_geometric.datasets import Amazon, HeterophilousGraphDataset, Planetoid

    if name in {"Cora", "PubMed"}:
        return Planetoid(str(root), name=name)
    if name == "AmazonPhoto":
        return Amazon(str(root), name="Photo")
    pyg_names = {"RomanEmpire": "Roman-empire", "AmazonRatings": "Amazon-ratings"}
    return HeterophilousGraphDataset(str(root), name=pyg_names[name])
