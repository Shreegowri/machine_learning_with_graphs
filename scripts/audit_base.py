"""Audit completed base runs without reselecting models or using test outcomes."""
from pathlib import Path
import argparse
import json
import time

import numpy as np

from correct_smooth.data import assert_partition, load_graph
from correct_smooth.propagation import predict_cs
from correct_smooth.utils import fingerprint, read_json, write_csv, write_json


def audit(root, data_dir):
    root = Path(root)
    records = []
    for dataset in ["Cora", "PubMed"]:
        graph = load_graph(dataset, data_dir)
        for directory in sorted((root / dataset).glob("seed_*")):
            if not (directory / "complete.json").exists():
                continue
            with np.load(directory / "splits.npz") as archive:
                split = {key: archive[key] for key in archive.files}
            assert_partition(split, graph.n)
            parameters = read_json(directory / "selected_parameters.json")
            with np.load(directory / "predictions.npz") as predictions:
                for model in parameters:
                    base = predictions[f"{model}__base__train"]
                    assert np.isfinite(base).all()
                    np.testing.assert_allclose(base.sum(axis=1), 1, atol=1e-5)
                    params = parameters[model]["cs_autoscale"]["parameters"]
                    started = time.perf_counter()
                    scores = predict_cs(base, split["train"], graph.y[split["train"]], graph.adjacency, params)
                    elapsed = time.perf_counter() - started
                    np.testing.assert_allclose(scores, predictions[f"{model}__cs_autoscale__train"], atol=2e-6)
                    longer = predict_cs(base, split["train"], graph.y[split["train"]], graph.adjacency, {**params, "steps": 200})
                    valid = split["validation"]
                    records.append({"dataset": dataset, "seed": int(directory.name.split('_')[-1]), "model": model,
                                    "selected_cs_inference_seconds_cpu": elapsed,
                                    "validation_prediction_change_50_to_200": float(np.mean(scores[valid].argmax(1) != longer[valid].argmax(1))),
                                    "validation_max_score_change_50_to_200": float(np.abs(scores[valid] - longer[valid]).max())})
    write_csv(root / "numerical_audit.csv", records)
    sources = {str(p): fingerprint(p.read_bytes().hex()) for p in sorted(Path("correct_smooth").glob("*.py"))}
    write_json(root / "audit_status.json", {"passed": True, "predictor_runs_checked": len(records),
                                           "source_fingerprints": sources,
                                           "checks": ["split partition", "finite normalized base scores", "saved/recomputed C&S agreement"],
                                           "sensitivity": "50 versus 200 propagation steps on validation nodes only; no settings changed"})
    print(json.dumps({"passed": True, "predictor_runs_checked": len(records)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs/base")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    audit(args.root, args.data_dir)

