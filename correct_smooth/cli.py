from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load_config(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError("Configuration inheritance contains a cycle")
    seen.add(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = config.pop("inherits", None)
    return {**(load_config(path.parent / parent, seen) if parent else {}), **config}


def main():
    parser = argparse.ArgumentParser(description="Reproduce the transductive Cora and PubMed benchmarks.")
    parser.add_argument("stage", choices=["prepare", "base", "report"])
    parser.add_argument("--config", default="configs/base.yaml", help="Benchmark settings (default: configs/base.yaml)")
    parser.add_argument("--dataset", choices=["Cora", "PubMed"], nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--report-stage", choices=["base"], help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help="Use one seed, five epochs and a small propagation grid")
    args = parser.parse_args()
    config = load_config(args.config)
    for argument, key in [(args.dataset, "datasets"), (args.seeds, "seeds"), (args.device, "device"), (args.output_dir, "output_dir")]:
        if argument is not None:
            config[key] = argument
    config["stage"] = args.stage
    if args.smoke:
        config.update(seeds=[0], mlp_epochs=5, linear_epochs=5, alphas=[0.5, 0.9], scales=[1, 5], propagation_steps=5)
        config["query_count"] = 5
        config["output_dir"] = str(Path(config["output_dir"]) / "smoke")
    if args.stage == "prepare":
        from .data import load_graph
        for dataset in config["datasets"]:
            graph = load_graph(dataset, config["data_dir"])
            print(f"{dataset}: {graph.n} nodes, {graph.adjacency.nnz // 2} undirected edges")
    elif args.stage == "base":
        from .base import run_base
        run_base(config)
    else:
        from .evaluation import base_report
        base_report(Path(config["output_dir"]) / "base", config["seeds"], config["datasets"])

