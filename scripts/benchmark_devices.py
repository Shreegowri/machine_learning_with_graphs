"""Time identical full training schedules on CPU/GPU; never reuse timed fits."""
from datetime import datetime, timezone
from pathlib import Path
import os
import platform
import time

import numpy as np
import torch

from correct_smooth.cli import load_config
from correct_smooth.data import load_graph
from correct_smooth.models import infer, train_predictor
from correct_smooth.propagation import predict_cs
from correct_smooth.protocols import arrival_partition, select_labels
from correct_smooth.utils import read_json, write_csv, write_json


def main():
    config = load_config("configs/degree.yaml")
    root = Path("runs/device_benchmark")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    trial_root = root / stamp
    cpu_name = platform.processor()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        pass
    hardware = {"cpu_name": cpu_name, "logical_cpus": os.cpu_count(), "threads_used": config["threads"],
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "epochs": config["mlp_epochs"], "repetitions": 3,
                "timing": "training includes every epoch's validation and checkpoint selection; excludes imports, dataset loading and model setup"}
    write_json(trial_root / "hardware.json", hardware)
    rows = []
    devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
    for dataset in ["Cora", "PubMed"]:
        graph = load_graph(dataset, config["data_dir"])
        for device in devices:
            for seed in range(3):
                part = arrival_partition(graph, seed, config)
                old = graph.induced(part["existing"])
                train = select_labels(old.y, old.degree, part["candidates"], part["quotas"], "random", seed)
                fit_config = {**config, "device": device}
                started = time.perf_counter()
                _, model, metadata = train_predictor(
                    old.x, train, old.y[train], part["validation"], old.y[part["validation"]],
                    graph.classes, "mlp_raw", fit_config, seed,
                    trial_root / dataset / device.replace(":", "_") / f"seed_{seed:03d}")
                fit_wall = time.perf_counter() - started
                order = np.concatenate([part["existing"], part["arriving"]])
                probabilities = infer(model, graph.x[order])
                adjacency = graph.adjacency[order][:, order].tocsr()
                params = read_json(Path("runs/degree") / dataset / f"seed_{seed:03d}" / "selected_parameters.json")["parameters"]
                timings = []
                for _ in range(3):
                    started = time.perf_counter()
                    predict_cs(probabilities, train, old.y[train], adjacency, params)
                    timings.append(time.perf_counter() - started)
                row = {"dataset": dataset, "device": device, "seed": seed,
                       "training_labels": len(train), "validation_labels": len(part["validation"]),
                       "epochs": config["mlp_epochs"], "threads": config["threads"],
                       "training_seconds": metadata["training_seconds"], "fit_wall_seconds": fit_wall,
                       "cs_cpu_seconds": float(np.median(timings))}
                rows.append(row)
                print(f"{dataset} {device} seed {seed}: 300 epochs {row['training_seconds']:.3f}s; C&S CPU {row['cs_cpu_seconds']:.4f}s", flush=True)
    summary = []
    for dataset in ["Cora", "PubMed"]:
        for device in devices:
            selected = [r for r in rows if r["dataset"] == dataset and r["device"] == device]
            summary.append({"dataset": dataset, "device": device, "repetitions": len(selected),
                            "median_training_seconds": float(np.median([r["training_seconds"] for r in selected])),
                            "min_training_seconds": min(r["training_seconds"] for r in selected),
                            "max_training_seconds": max(r["training_seconds"] for r in selected),
                            "median_cs_cpu_seconds": float(np.median([r["cs_cpu_seconds"] for r in selected]))})
    write_csv(trial_root / "timings.csv", rows)
    write_csv(trial_root / "summary.csv", summary)
    write_csv(root / "summary.csv", summary)
    write_json(root / "latest.json", {"trial_directory": str(trial_root), **hardware, "summary": summary})
    print(root / "summary.csv", flush=True)


if __name__ == "__main__":
    main()

