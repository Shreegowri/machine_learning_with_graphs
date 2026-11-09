from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .data import load_graph
from .diagnostics import DIAGNOSTIC_VERSION, correlations, graph_statistics, node_records, subgroup_indices
from .evaluation import classification
from .models import infer, train_predictor
from .propagation import predict_cs, tune_postprocessing
from .protocols import arrival_partition, edge_blocks, episode_graph, select_labels
from .utils import environment, fingerprint, read_json, write_csv, write_json


def require_base_gate(config):
    root = Path(config["base_results_dir"])
    status_file, audit_file = root / "reproduction_status.json", root / "audit_status.json"
    if not status_file.exists() or not audit_file.exists():
        raise ValueError("Complete the ten-seed base reproduction and scripts/audit_base.py before extensions")
    status, audit = read_json(status_file), read_json(audit_file)
    matched = {r["dataset"] for r in status["comparison"] if r["runs"] >= 10}
    if not status["completed"] or matched != {"Cora", "PubMed"} or not audit["passed"] or audit["predictor_runs_checked"] < 80:
        raise ValueError("The base reproduction/audit gate is not complete for both datasets")
    if status["numerical_gap_flagged"]:
        raise ValueError("Resolve the flagged reproduction gap before executing extensions")
    return {"base_results": str(root.resolve()), "base_comparison": status["comparison"], "audit_passed": True}


def evaluate_groups(base, cs, labels, records, classes, metadata, cohort):
    rows = []
    for group, indices in subgroup_indices(records).items():
        reference = classification(base, labels, indices, classes)
        for variant, scores in [("base", base), ("cs_autoscale", cs)]:
            result = classification(scores, labels, indices, classes)
            gain = None if not result["n"] else result["accuracy"] - reference["accuracy"]
            rows.append({**metadata, "cohort": cohort, "group": group, "variant": variant,
                         **result, "gain_over_base": gain})
    return rows


def evaluate_batch(graph, old, part, train, base_old, base_new, parameters, blocks,
                   allow_edges, metadata, directory, degree_cutoffs):
    n = old.n
    adjacency = episode_graph(*blocks, np.arange(len(part["arriving"])), allow_edges)
    probabilities = np.concatenate([base_old, base_new])
    labels = np.concatenate([old.y, graph.y[part["arriving"]]])
    ids = np.concatenate([old.node_ids, part["arriving"]])
    started = time.perf_counter()
    scores = predict_cs(probabilities, train, old.y[train], adjacency, parameters)
    elapsed = time.perf_counter() - started
    metadata = {**metadata, "cs_inference_seconds": elapsed, "episodes": 1}
    cohorts = {"arriving_all": n + np.arange(len(part["arriving"])),
               "arriving_matched": n + part["query"], "existing_test": part["test"]}
    indices = np.concatenate([cohorts["arriving_all"], cohorts["existing_test"]])
    records = node_records(adjacency, labels, ids, indices, train, n, probabilities, scores, degree_cutoffs)
    lookup = {r["local_index"]: r for r in records}
    rows, correlation_rows = [], []
    for cohort, selected in cohorts.items():
        cohort_records = [lookup[i] for i in selected]
        rows.extend(evaluate_groups(probabilities, scores, labels, cohort_records, graph.classes, metadata, cohort))
        correlation_rows.extend({**metadata, "cohort": cohort, **r} for r in correlations(cohort_records))
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "predictions.npz", original_node_ids=ids, base=probabilities, cs=scores)
    write_csv(directory / "nodes.csv", [{**metadata, **r} for r in records])
    statistics = {**metadata, **graph_statistics(adjacency, labels, n)}
    return rows, correlation_rows, [statistics]


def evaluate_singletons(graph, old, part, train, base_old, base_new, parameters, blocks,
                        metadata, directory, degree_cutoffs):
    queries = part["query"]
    base_queries, cs_queries, records, graph_rows = [], [], [], []
    existing_evaluations, old_predictions = [], []
    started = time.perf_counter()
    old_only = predict_cs(base_old, train, old.y[train], old.adjacency, parameters)
    total_seconds = time.perf_counter() - started
    for position, query in enumerate(queries):
        adjacency = episode_graph(*blocks, [query], False)
        probabilities = np.concatenate([base_old, base_new[[query]]])
        labels = np.concatenate([old.y, graph.y[part["arriving"][[query]]]])
        ids = np.concatenate([old.node_ids, part["arriving"][[query]]])
        started = time.perf_counter()
        if blocks[1][:, query].nnz == 0:
            # Exact disconnected-block calculation, not an extra model fallback.
            factor = 1 - parameters["smoothing_alpha"] if parameters["steps"] else 1.0
            scores = np.concatenate([old_only, factor * base_new[[query]]])
        else:
            scores = predict_cs(probabilities, train, old.y[train], adjacency, parameters)
        total_seconds += time.perf_counter() - started
        record = node_records(adjacency, labels, ids, [old.n], train, old.n,
                              probabilities, scores, degree_cutoffs)[0]
        record["local_index"] = position
        records.append(record)
        base_queries.append(probabilities[-1])
        cs_queries.append(scores[-1])
        old_predictions.append(scores[part["test"]].argmax(axis=1))
        existing_evaluations.append(classification(scores, labels, part["test"], graph.classes))
        graph_rows.append({**metadata, "arrival_node_id": int(ids[-1]), **graph_statistics(adjacency, labels, old.n)})
        if (position + 1) % 50 == 0:
            print(f"    singleton {position + 1}/{len(queries)}", flush=True)
    metadata = {**metadata, "cs_inference_seconds": total_seconds, "episodes": len(queries)}
    query_labels = graph.y[part["arriving"][queries]]
    rows = evaluate_groups(np.asarray(base_queries), np.asarray(cs_queries), query_labels,
                           records, graph.classes, metadata, "arriving_matched")
    reference = classification(base_old, old.y, part["test"], graph.classes)
    for variant in ["base", "cs_autoscale"]:
        result = reference.copy() if variant == "base" else {
            "n": len(part["test"]),
            "accuracy": float(np.mean([r["accuracy"] for r in existing_evaluations])),
            "macro_f1": float(np.mean([r["macro_f1"] for r in existing_evaluations]))}
        rows.append({**metadata, "cohort": "existing_test", "group": "all", "variant": variant,
                     **result, "gain_over_base": result["accuracy"] - reference["accuracy"],
                     "aggregation": "mean of episode metrics; same existing test nodes in every episode"})
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "predictions.npz", query_node_ids=part["arriving"][queries],
                        base=np.asarray(base_queries), cs=np.asarray(cs_queries),
                        existing_test_node_ids=old.node_ids[part["test"]],
                        existing_test_cs_predictions=np.asarray(old_predictions),
                        existing_test_base_predictions=base_old[part["test"]].argmax(axis=1))
    write_csv(directory / "nodes.csv", [{**metadata, **r} for r in records])
    return rows, [{**metadata, "cohort": "arriving_matched", **r} for r in correlations(records)], graph_rows


def run_extension(config):
    from .extension_report import extension_report
    gate = require_base_gate(config)
    if config["correction_method"] != "autoscale":
        raise ValueError("Extensions prespecify Autoscale; FDiff remains a base-paper comparison")
    stage = config["stage"]
    root = Path(config["output_dir"]) / stage
    root.mkdir(parents=True, exist_ok=True)
    protocol = {k: v for k, v in config.items() if k not in {"datasets", "seeds"}}
    if (root / "protocol.json").exists() and read_json(root / "protocol.json") != protocol:
        raise ValueError("Output settings changed; choose a different --output-dir")
    write_json(root / "protocol.json", protocol)
    write_json(root / "configuration.json", config)
    write_json(root / "gate.json", gate)
    write_json(root / "environment.json", environment())
    for dataset in config["datasets"]:
        graph = load_graph(dataset, config["data_dir"])
        reference_config = read_json(Path(config["base_results_dir"]) / dataset / "seed_000" / "configuration.json")
        if reference_config["graph_sha256"] != graph.digest:
            raise ValueError("Dataset differs from the audited base reproduction")
        for seed in config["seeds"]:
            directory = root / dataset / f"seed_{seed:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            signature = fingerprint(protocol, graph.digest, seed, "extension_v1")
            if ((directory / "complete.json").exists()
                    and read_json(directory / "complete.json").get("signature") == signature
                    and read_json(directory / "complete.json").get("diagnostic_version") == DIAGNOSTIC_VERSION):
                print(f"{stage} {dataset} seed {seed}: cached complete run", flush=True)
                continue
            part = arrival_partition(graph, seed, config)
            old = graph.induced(part["existing"])
            degree_cutoffs = np.quantile(old.degree, [.25, .5, .75])
            np.savez_compressed(directory / "partition.npz", **part)
            write_json(directory / "configuration.json", {**config, "seed": seed, "dataset": dataset,
                       "existing_graph_sha256": old.digest, "degree_cutoffs": degree_cutoffs,
                       "arrival_node_count": len(part["arriving"]), "existing_node_count": old.n,
                       "training_label_count": int(part["quotas"].sum()), "class_quotas": part["quotas"]})
            random_train = select_labels(old.y, old.degree, part["candidates"], part["quotas"], "random", seed)
            model_root = Path(config["output_dir"]) / "extension_models" / dataset / f"seed_{seed:03d}"
            random_base, random_model, random_training = train_predictor(
                old.x, random_train, old.y[random_train], part["validation"], old.y[part["validation"]],
                graph.classes, "mlp_raw", config, seed, model_root / "random")
            tuning_start = time.perf_counter()
            tuned = tune_postprocessing(random_base, old.adjacency, random_train, old.y[random_train],
                                       part["validation"], old.y[part["validation"]], config["alphas"],
                                       config["scales"], config["propagation_steps"], methods=("autoscale",))
            parameters = tuned["cs_autoscale"]["parameters"]
            write_json(directory / "selected_parameters.json", {"parameters": parameters,
                       "selected_on": "random-policy existing validation nodes; arrivals absent",
                       "validation_accuracy": tuned["cs_autoscale"]["validation_accuracy"],
                       "tuning_seconds": time.perf_counter() - tuning_start})
            metrics, correlation_rows, graph_rows = [], [], []
            for policy in config["policies"]:
                policy_directory = directory / policy
                policy_directory.mkdir(parents=True, exist_ok=True)
                train = select_labels(old.y, old.degree, part["candidates"], part["quotas"], policy, seed)
                np.savez_compressed(policy_directory / "labels.npz", local_train=train, global_train=old.node_ids[train],
                                    class_quotas=part["quotas"], selected_degrees=old.degree[train])
                if policy == "random":
                    base_old, model, training = random_base, random_model, random_training
                else:
                    base_old, model, training = train_predictor(
                        old.x, train, old.y[train], part["validation"], old.y[part["validation"]],
                        graph.classes, "mlp_raw", config, seed, model_root / policy)
                # The first access to arriving features by the fitted predictor is here.
                base_new = infer(model, graph.x[part["arriving"]])
                for retention in config["cross_edge_retentions"]:
                    blocks = edge_blocks(graph, part["existing"], part["arriving"], seed, retention)
                    common = {"stage": stage, "dataset": dataset, "seed": seed, "policy": policy,
                              "retention": retention, "model": "mlp_raw", "label_access": "train",
                              "training_seconds": training["training_seconds"]}
                    for allow_edges in config["arrival_edge_options"]:
                        metadata = {**common, "protocol": "batch", "arriving_edges": bool(allow_edges)}
                        condition = policy_directory / f"batch_retention_{retention:g}_newedges_{int(allow_edges)}"
                        result = evaluate_batch(graph, old, part, train, base_old, base_new, parameters,
                                                blocks, allow_edges, metadata, condition, degree_cutoffs)
                        metrics.extend(result[0]); correlation_rows.extend(result[1]); graph_rows.extend(result[2])
                    if stage == "arrival":
                        metadata = {**common, "protocol": "singleton", "arriving_edges": False}
                        condition = policy_directory / f"singleton_retention_{retention:g}"
                        result = evaluate_singletons(graph, old, part, train, base_old, base_new, parameters,
                                                     blocks, metadata, condition, degree_cutoffs)
                        metrics.extend(result[0]); correlation_rows.extend(result[1]); graph_rows.extend(result[2])
                    print(f"{stage} {dataset} seed {seed} {policy} retention={retention:g}: complete", flush=True)
            write_json(directory / "metrics.json", metrics)
            write_csv(directory / "correlations.csv", correlation_rows)
            write_csv(directory / "graph_statistics.csv", graph_rows)
            write_json(directory / "complete.json", {"signature": signature, "completed": True, "diagnostic_version": DIAGNOSTIC_VERSION})
            extension_report(root, config["datasets"], config["seeds"])
    extension_report(root, config["datasets"], config["seeds"])

