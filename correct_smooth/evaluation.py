from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score

from .utils import read_json, write_csv, write_json


def classification(scores, labels, indices, classes):
    indices = np.asarray(indices)
    if len(indices) == 0:
        return {"n": 0, "accuracy": None, "macro_f1": None}
    predicted = scores[indices].argmax(axis=1)
    return {"n": len(indices), "accuracy": float(np.mean(predicted == labels[indices])),
            "macro_f1": float(f1_score(labels[indices], predicted, labels=np.arange(classes), average="macro", zero_division=0))}


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "runs": 0}
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values))) if len(values) > 1 else float("nan")
    return {"mean": mean, "std": sd, "ci95_low": mean - half, "ci95_high": mean + half, "runs": len(values)}


def aggregate(rows, group_columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k) for k in group_columns)].append(row)
    output = []
    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        record = dict(zip(group_columns, key))
        for metric in ["accuracy", "macro_f1", "gain_over_base"]:
            values = [r[metric] for r in group if r.get(metric) is not None]
            for statistic, value in mean_ci(values).items():
                record[f"{metric}_{statistic}"] = value
        record["nodes_per_run_mean"] = float(np.mean([r["n"] for r in group]))
        output.append(record)
    return output


def base_report(root, expected_seeds=None, expected_datasets=None):
    root = Path(root)
    rows = []
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        rows.extend(read_json(path))
    summary = aggregate(rows, ["dataset", "model", "variant", "label_access", "cohort"])
    write_csv(root / "results.csv", rows)
    write_csv(root / "summary.csv", summary)
    targets = {"Cora": 0.8739, "PubMed": 0.8933}
    comparison = []
    for row in summary:
        if row["model"] == "mlp_spectral" and row["variant"] == "cs_autoscale" and row["label_access"] == "train":
            difference = row["accuracy_mean"] - targets[row["dataset"]]
            comparison.append({"dataset": row["dataset"], "paper_accuracy": targets[row["dataset"]],
                               "accuracy_mean": row["accuracy_mean"], "accuracy_std": row["accuracy_std"],
                               "difference_percentage_points": difference * 100,
                               "runs": row["accuracy_runs"], "investigate": abs(difference) > 0.02})
    write_csv(root / "paper_comparison.csv", comparison)
    lines = ["# Base reproduction", "", "Ten-seed runs are the intended experiment; inspect the run count below.", "",
             "| Dataset | Paper MLP + Autoscale | Reproduced mean +/- SD | Gap (pp) | Runs |", "|---|---:|---:|---:|---:|"]
    for item in comparison:
        lines.append(f"| {item['dataset']} | {100 * item['paper_accuracy']:.2f}% | {100 * item['accuracy_mean']:.2f} +/- {100 * item['accuracy_std']:.2f}% | {item['difference_percentage_points']:+.2f} | {item['runs']} |")
    lines += ["", "## All training-label-only results", "", "| Dataset | Predictor | Method | Accuracy (%) | Macro-F1 | C&S/base gain (pp) |", "|---|---|---|---:|---:|---:|"]
    for item in summary:
        if item["label_access"] != "train":
            continue
        gain = item["gain_over_base_mean"]
        gain_text = "n/a" if gain is None else f"{100 * gain:+.2f}"
        lines.append(f"| {item['dataset']} | {item['model']} | {item['variant']} | {100 * item['accuracy_mean']:.2f} +/- {100 * item['accuracy_std']:.2f} | {item['macro_f1_mean']:.4f} | {gain_text} |")
    lines += ["", "Table 4 variants (validation labels added only during final smoothing) are separately labeled in summary.csv.",
              "The reference is the supplied arXiv v2 PDF. Actual Planetoid edge counts and unpublished original splits/settings limit exact score replication.", ""]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    expected_seeds = list(range(10)) if expected_seeds is None else expected_seeds
    expected_datasets = ["Cora", "PubMed"] if expected_datasets is None else expected_datasets
    complete = all((root / dataset / f"seed_{seed:03d}" / "complete.json").exists()
                   for dataset in expected_datasets for seed in expected_seeds)
    write_json(root / "reproduction_status.json", {
        "completed": complete, "datasets": expected_datasets, "seeds": expected_seeds,
        "comparison": comparison, "numerical_gap_flagged": any(r["investigate"] for r in comparison),
        "note": "Completion records execution, not exact paper replication; review any flagged gaps before extensions.",
    })
    _plot_base(root, summary)
    return comparison


def _plot_base(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    datasets = sorted({r["dataset"] for r in summary})
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4), squeeze=False)
    variants = ["base", "smooth", "cs_autoscale", "cs_fixed"]
    for ax, dataset in zip(axes[0], datasets):
        selected = {r["variant"]: r for r in summary if r["dataset"] == dataset and r["model"] == "mlp_spectral" and r["label_access"] == "train"}
        present = [v for v in variants if v in selected]
        ax.bar(present, [100 * selected[v]["accuracy_mean"] for v in present],
               yerr=[100 * selected[v]["accuracy_std"] for v in present], color=["#536c8d", "#73b3a2", "#287f70", "#b09c58"][:len(present)], capsize=4)
        ax.set(title=dataset, ylabel="Test accuracy (%)", ylim=(0, 100))
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Spectral MLP reproduction; error bars: seed standard deviation")
    fig.tight_layout()
    fig.savefig(root / "reproduction.png", dpi=160)
    plt.close(fig)

