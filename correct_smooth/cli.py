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
    parser = argparse.ArgumentParser(description="Correct & Smooth reproducible experiments")
    parser.add_argument("stage", choices=["prepare", "base", "arrival", "degree", "report"])
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=["Cora", "PubMed"], nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--report-stage", choices=["base", "arrival", "degree"], default="base")
    parser.add_argument("--smoke", action="store_true", help="Separate 1-seed, 5-epoch, tiny-grid check; never a reproduction result")
    args = parser.parse_args()
    config_stage = args.report_stage if args.stage == "report" else args.stage
    config = load_config(args.config or f"configs/{config_stage if config_stage in {'arrival', 'degree'} else 'base'}.yaml")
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
    elif args.stage == "report":
        if args.report_stage == "base":
            from .evaluation import base_report
            base_report(Path(config["output_dir"]) / "base", config["seeds"], config["datasets"])
        else:
            from .extension_report import extension_report
            extension_report(Path(config["output_dir"]) / args.report_stage, config["datasets"], config["seeds"])
    else:
        from .extensions import run_extension
        run_extension(config)

