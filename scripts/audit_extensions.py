"""Verify saved extension budgets, visibility, pairing and evaluation artifacts."""
from pathlib import Path
import argparse

import numpy as np

from correct_smooth.data import load_graph
from correct_smooth.utils import read_json, write_csv, write_json


def audit(output_dir="runs", data_dir="data"):
    root = Path(output_dir)
    records = []
    for dataset in ["Cora", "PubMed"]:
        graph = load_graph(dataset, data_dir)
        for seed in range(10):
            relative = Path(dataset) / f"seed_{seed:03d}"
            arrival_dir, degree_dir = root / "arrival" / relative, root / "degree" / relative
            assert (arrival_dir / "complete.json").exists() and (degree_dir / "complete.json").exists()
            with np.load(arrival_dir / "partition.npz") as data:
                part = {key: data[key] for key in data.files}
            with np.load(degree_dir / "partition.npz") as other:
                for key, value in part.items():
                    np.testing.assert_array_equal(value, other[key])
            old = graph.induced(part["existing"])
            assert len(np.intersect1d(part["existing"], part["arriving"])) == 0
            assert read_json(arrival_dir / "configuration.json")["existing_graph_sha256"] == old.digest
            a_params, d_params = read_json(arrival_dir / "selected_parameters.json"), read_json(degree_dir / "selected_parameters.json")
            assert a_params["parameters"] == d_params["parameters"]
            for policy in ["random", "degree_weighted", "degree_coverage"]:
                with np.load(degree_dir / policy / "labels.npz") as masks:
                    labels = masks["local_train"]
                    np.testing.assert_array_equal(masks["global_train"], old.node_ids[labels])
                    np.testing.assert_array_equal(np.bincount(old.y[labels], minlength=graph.classes), part["quotas"])
                    assert not np.intersect1d(labels, part["test"]).size
                    assert not np.intersect1d(labels, part["validation"]).size
                    records.append({"dataset": dataset, "seed": seed, "policy": policy, "labeled_nodes": len(labels),
                                    "mean_selected_degree": float(old.degree[labels].mean()),
                                    "min_selected_degree": float(old.degree[labels].min()),
                                    "max_selected_degree": float(old.degree[labels].max())})
            batch_path = "batch_retention_1_newedges_1/predictions.npz"
            with np.load(arrival_dir / "random" / batch_path) as a, np.load(degree_dir / "random" / batch_path) as d:
                np.testing.assert_array_equal(a["original_node_ids"], d["original_node_ids"])
                np.testing.assert_array_equal(a["base"], d["base"])
                np.testing.assert_allclose(a["cs"], d["cs"], rtol=0, atol=0)
            queries = None
            for retention in [0, .25, 1]:
                with np.load(arrival_dir / "random" / f"singleton_retention_{retention:g}" / "predictions.npz") as predictions:
                    current = predictions["query_node_ids"]
                    np.testing.assert_array_equal(current, part["arriving"][part["query"]])
                    if queries is not None:
                        np.testing.assert_array_equal(current, queries)
                    queries = current.copy()
                    assert np.isfinite(predictions["cs"]).all()
                    if retention == 0:
                        np.testing.assert_array_equal(predictions["base"].argmax(1), predictions["cs"].argmax(1))
    write_csv(root / "label_selection_audit.csv", records)
    write_json(root / "extension_audit.json", {"passed": True, "dataset_seed_pairs": 20,
                                               "policy_runs": len(records), "paired_random_predictions_identical": True})
    print("Extension audit passed: 20 paired dataset/seed splits, 60 policy runs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    audit(args.output_dir, args.data_dir)

