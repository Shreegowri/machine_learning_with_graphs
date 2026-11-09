"""Rebuild subgroup metrics from saved predictions; never fit or tune models."""
from pathlib import Path
import argparse
import csv

import numpy as np

from correct_smooth.data import load_graph
from correct_smooth.diagnostics import DIAGNOSTIC_VERSION, correlations
from correct_smooth.extension_report import extension_report
from correct_smooth.extensions import evaluate_groups
from correct_smooth.utils import read_json, write_csv, write_json


CONDITION_KEYS = ["policy", "protocol", "retention", "arriving_edges"]
METADATA_KEYS = ["stage", "dataset", "seed", "policy", "protocol", "retention", "arriving_edges",
                 "model", "label_access", "training_seconds", "cs_inference_seconds", "inference_seconds", "episodes"]
INT_KEYS = ["node_id", "local_index", "label", "degree", "degree_group", "existing_neighbors", "labeled_neighbors",
            "base_prediction", "cs_prediction", "base_error", "cs_error", "correctness_gain"]


def identity(row):
    return tuple(row[k] for k in CONDITION_KEYS)


def refresh(output_dir, data_dir):
    output_dir = Path(output_dir)
    checked = 0
    for stage in ["arrival", "degree"]:
        root = output_dir / stage
        for dataset in ["Cora", "PubMed"]:
            graph = load_graph(dataset, data_dir)
            for directory in sorted((root / dataset).glob("seed_*")):
                if not (directory / "complete.json").exists():
                    continue
                config = read_json(directory / "configuration.json")
                old_metrics = read_json(directory / "metrics.json")
                with np.load(directory / "partition.npz") as archive:
                    part = {key: archive[key] for key in archive.files}
                new_metrics, new_correlations = [], []
                conditions = {identity(r) for r in old_metrics}
                for key in sorted(conditions, key=str):
                    previous = [r for r in old_metrics if identity(r) == key]
                    first = previous[0]
                    metadata = {k: first[k] for k in METADATA_KEYS if k in first}
                    policy, protocol, retention, edges = key
                    suffix = f"batch_retention_{retention:g}_newedges_{int(edges)}" if protocol == "batch" else f"singleton_retention_{retention:g}"
                    condition = directory / policy / suffix
                    with (condition / "nodes.csv").open(newline="", encoding="utf-8") as handle:
                        records = list(csv.DictReader(handle))
                    for record in records:
                        for field in INT_KEYS:
                            record[field] = int(record[field])
                        for field in ["isolated", "reaches_training_component"]:
                            record[field] = record[field] == "True"
                        record["homophily"] = float(record["homophily"]) if record["homophily"] else None
                        record["degree_group"] = int(np.searchsorted(config["degree_cutoffs"], record["degree"], side="left"))
                    with np.load(condition / "predictions.npz") as predictions:
                        if protocol == "batch":
                            ids = predictions["original_node_ids"]
                            n = config["existing_node_count"]
                            cohorts = {"arriving_all": np.arange(n, len(ids)), "arriving_matched": n + part["query"], "existing_test": part["test"]}
                            lookup = {r["local_index"]: r for r in records}
                            for cohort, indices in cohorts.items():
                                selected = [lookup[i] for i in indices]
                                new_metrics.extend(evaluate_groups(predictions["base"], predictions["cs"], graph.y[ids], selected, graph.classes, metadata, cohort))
                                new_correlations.extend({**metadata, "cohort": cohort, **r} for r in correlations(selected))
                        else:
                            ids = predictions["query_node_ids"]
                            new_metrics.extend(evaluate_groups(predictions["base"], predictions["cs"], graph.y[ids], records, graph.classes, metadata, "arriving_matched"))
                            new_metrics.extend(r for r in previous if r["cohort"] == "existing_test")
                            new_correlations.extend({**metadata, "cohort": "arriving_matched", **r} for r in correlations(records))
                    write_csv(condition / "nodes.csv", records)
                # A grouping-only refresh must preserve every overall metric.
                def overall(rows):
                    return {identity(r) + (r["cohort"], r["variant"]): [r["accuracy"], r["macro_f1"], r["n"]]
                            for r in rows if r["group"] == "all"}
                before, after = overall(old_metrics), overall(new_metrics)
                assert before.keys() == after.keys()
                for key in before:
                    np.testing.assert_allclose(before[key], after[key], rtol=0, atol=0)
                write_json(directory / "metrics.json", new_metrics)
                write_csv(directory / "correlations.csv", new_correlations)
                complete = read_json(directory / "complete.json")
                write_json(directory / "complete.json", {**complete, "diagnostic_version": DIAGNOSTIC_VERSION})
                checked += 1
        stage_config = read_json(root / "configuration.json")
        extension_report(root, stage_config["datasets"], stage_config["seeds"])
    write_json(output_dir / "diagnostic_refresh.json", {"passed": True, "seed_directories": checked,
                                                       "overall_metrics_identical": True, "diagnostic_version": DIAGNOSTIC_VERSION})
    print(f"Refreshed {checked} seed directories; every overall metric is unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    refresh(args.output_dir, args.data_dir)

