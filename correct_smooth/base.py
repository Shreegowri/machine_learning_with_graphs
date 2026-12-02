from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import assert_partition, base_split, load_graph
from .evaluation import base_report, classification
from .models import train_predictor
from .propagation import normalize, smooth, tune_postprocessing
from .spectral import cached_spectral
from .utils import environment, fingerprint, read_json, write_json


def run_base(config):
    root = Path(config["output_dir"]) / "base"
    root.mkdir(parents=True, exist_ok=True)
    experiment = {k: v for k, v in config.items() if k not in {"seeds", "datasets"}}
    if (root / "protocol.json").exists() and read_json(root / "protocol.json") != experiment:
        raise ValueError("This output directory contains different settings; choose --output-dir for a new experiment")
    write_json(root / "protocol.json", experiment)
    write_json(root / "environment.json", environment())
    write_json(root / "configuration.json", config)
    for dataset in config["datasets"]:
        graph = load_graph(dataset, config["data_dir"])
        print(f"{dataset}: {graph.n} nodes, {graph.adjacency.nnz // 2} undirected edges", flush=True)
        spectral_x = None
        if any("spectral" in model for model in config["models"]):
            started = time.perf_counter()
            embedding = cached_spectral(graph, config["data_dir"], config["spectral_dimensions"])
            spectral_x = np.concatenate([graph.x, embedding], axis=1)
            print(f"  spectral features ready ({time.perf_counter() - started:.1f}s)", flush=True)
        for seed in config["seeds"]:
            directory = root / dataset / f"seed_{seed:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            split = base_split(graph.n, seed)
            assert_partition(split, graph.n)
            np.savez_compressed(directory / "splits.npz", **split)
            run_config = {k: v for k, v in config.items() if k not in {"seeds", "datasets"}}
            signature = fingerprint(run_config, graph.digest, seed, "base_v1")
            if (directory / "complete.json").exists() and read_json(directory / "complete.json").get("signature") == signature:
                print(f"  seed {seed}: cached complete run", flush=True)
                continue
            write_json(directory / "configuration.json", {**run_config, "dataset": dataset, "seed": seed, "graph_sha256": graph.digest})
            rows, saved_predictions, selected = [], {}, {}
            train, validation, test = split["train"], split["validation"], split["test"]
            for model_name in config["models"]:
                started = time.perf_counter()
                features = spectral_x if "spectral" in model_name else graph.x
                probabilities, _, training = train_predictor(features, train, graph.y[train], validation,
                                                              graph.y[validation], graph.classes, model_name,
                                                              config, seed, directory / "checkpoints")
                tuning_started = time.perf_counter()
                tuned = tune_postprocessing(probabilities, graph.adjacency, train, graph.y[train], validation,
                                            graph.y[validation], config["alphas"], config["scales"], config["propagation_steps"])
                tuning_seconds = time.perf_counter() - tuning_started
                # Test labels are accessed only after every setting for this model is frozen.
                base_metrics = classification(probabilities, graph.y, test, graph.classes)
                entries = [("base", "train", probabilities)]
                for variant, result in tuned.items():
                    if variant == "lp" and model_name != config["models"][0]:
                        continue
                    entries.append((variant, "train", result["scores"]))
                    if config["include_validation_smoothing"] and variant.startswith("cs_"):
                        anchors = np.concatenate([train, validation])
                        scores = smooth(result["corrected"], anchors, graph.y[anchors], normalize(graph.adjacency),
                                        result["parameters"]["smoothing_alpha"], config["propagation_steps"])
                        entries.append((variant, "train_plus_validation_smoothing", scores))
                for variant, access, scores in entries:
                    metrics = classification(scores, graph.y, test, graph.classes)
                    rows.append({"stage": "base", "dataset": dataset, "seed": seed,
                                 "model": "label_propagation" if variant == "lp" else model_name,
                                 "variant": variant, "label_access": access, "cohort": "test", **metrics,
                                 "gain_over_base": metrics["accuracy"] - base_metrics["accuracy"] if variant != "lp" else None,
                                 "training_seconds": training["training_seconds"] if variant != "lp" else 0,
                                 "tuning_seconds": tuning_seconds, "parameter_count": training["parameters"] if variant != "lp" else 0})
                    saved_predictions[f"{model_name}__{variant}__{access}"] = scores
                selected[model_name] = {k: {"parameters": v["parameters"], "validation_accuracy": v["validation_accuracy"]} for k, v in tuned.items()}
                cs_accuracy = classification(tuned["cs_autoscale"]["scores"], graph.y, test, graph.classes)["accuracy"]
                print(f"  seed {seed} {model_name}: base={base_metrics['accuracy']:.4f}, C&S={cs_accuracy:.4f}, {time.perf_counter() - started:.1f}s", flush=True)
                write_json(directory / "selected_parameters.json", selected)
            np.savez_compressed(directory / "predictions.npz", **saved_predictions)
            write_json(directory / "metrics.json", rows)
            write_json(directory / "complete.json", {"signature": signature, "completed": True})
            base_report(root, config["seeds"], config["datasets"])
    comparison = base_report(root, config["seeds"], config["datasets"])
    print(f"Reproduction table: {root / 'paper_comparison.csv'}", flush=True)
    for row in comparison:
        print(row, flush=True)

