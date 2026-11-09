from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .evaluation import aggregate, mean_ci
from .utils import read_json, write_csv, write_json


GROUP_COLUMNS = ["dataset", "policy", "protocol", "retention", "arriving_edges", "variant", "cohort", "group"]


def extension_report(root, datasets, seeds):
    root = Path(root)
    rows = []
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        rows.extend(read_json(path))
    summary = aggregate(rows, GROUP_COLUMNS)
    write_csv(root / "results.csv", rows)
    write_csv(root / "summary.csv", summary)
    comparisons = []
    references = {(r["dataset"], r["seed"], r["cohort"], r["group"], r["variant"]): r
                  for r in rows if r["policy"] == "random" and r["protocol"] == "batch" and r["retention"] == 1 and r["arriving_edges"]}
    paired = defaultdict(list)
    for row in rows:
        if row["policy"] == "random" or row["accuracy"] is None:
            continue
        key = (row["dataset"], row["seed"], row["cohort"], row["group"], row["variant"])
        reference = references.get(key)
        if reference is not None and reference["accuracy"] is not None:
            paired[(row["dataset"], row["policy"], row["cohort"], row["group"], row["variant"])].append(row["accuracy"] - reference["accuracy"])
    for key, differences in paired.items():
        comparisons.append({**dict(zip(["dataset", "policy", "cohort", "group", "variant"], key)), **mean_ci(differences)})
    write_csv(root / "paired_policy_comparisons.csv", comparisons)
    primary = [r for r in summary if r["group"] == "all" and r["cohort"] == "arriving_all" and r["protocol"] == "batch" and r["retention"] == 1 and r["arriving_edges"]]
    lines = [f"# {root.name.title()} experiment", "", "Primary protocol: full batch, all available incident edges; training labels only.", "",
             "| Dataset | Label policy | Model | Accuracy mean +/- SD (%) | Gain over MLP (pp) | Runs |",
             "|---|---|---|---:|---:|---:|"]
    for row in primary:
        lines.append(f"| {row['dataset']} | {row['policy']} | {row['variant']} | {100 * row['accuracy_mean']:.2f} +/- {100 * row['accuracy_std']:.2f} | {100 * row['gain_over_base_mean']:+.2f} | {row['accuracy_runs']} |")
    lines += ["", "All protocol, connectivity, degree, and label-neighbor cohorts are in summary.csv. Paired 95% intervals use seed-level differences.",
              "Singleton existing-node results average episode metrics within each seed; episodes are not independent statistical replicates.",
              "Homophily and error correlations are descriptive, computed after prediction; no evaluation labels enter propagation.",
              "Findings apply to simulated arrivals on these two graphs and the tested visibility/retention protocols.", ""]
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    completed = all((root / dataset / f"seed_{seed:03d}" / "complete.json").exists() for dataset in datasets for seed in seeds)
    write_json(root / "status.json", {"completed": completed, "datasets": datasets, "seeds": seeds})
    diagnostic_summaries(root)
    plot_primary(root, primary)
    plot_subgroups(root, summary)


def diagnostic_summaries(root):
    correlation_groups = defaultdict(list)
    condition_keys = ["dataset", "policy", "protocol", "retention", "arriving_edges"]
    for path in root.glob("*/seed_*/correlations.csv"):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = tuple(row[k] for k in condition_keys + ["cohort", "group", "target"])
                if row["spearman_rho"]:
                    correlation_groups[key].append(float(row["spearman_rho"]))
    write_csv(root / "correlation_summary.csv", [
        {**dict(zip(condition_keys + ["cohort", "group", "target"], key)), **mean_ci(values)}
        for key, values in correlation_groups.items()])
    per_seed = defaultdict(list)
    for path in root.glob("*/seed_*/graph_statistics.csv"):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for metric, value in row.items():
                    if ("homophily" in metric or metric.endswith("_edges")) and metric != "arriving_edges" and value:
                        key = tuple(row[k] for k in condition_keys) + (metric, row["seed"])
                        per_seed[key].append(float(value))
    groups = defaultdict(list)
    for key, values in per_seed.items():
        groups[key[:-1]].append(float(np.mean(values)))
    write_csv(root / "homophily_summary.csv", [
        {**dict(zip(condition_keys + ["metric"], key)), **mean_ci(values)} for key, values in groups.items()])


def plot_primary(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    datasets = sorted({r["dataset"] for r in rows})
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        policies = sorted({r["policy"] for r in rows if r["dataset"] == dataset})
        for j, variant in enumerate(["base", "cs_autoscale"]):
            selected = {(r["policy"]): r for r in rows if r["dataset"] == dataset and r["variant"] == variant}
            ax.bar(np.arange(len(policies)) + (j - .5) * .35,
                   [100 * selected[p]["accuracy_mean"] for p in policies], width=.35,
                   yerr=[100 * selected[p]["accuracy_std"] for p in policies], capsize=3,
                   label="MLP" if variant == "base" else "MLP + C&S", color="#536c8d" if variant == "base" else "#287f70")
        ax.set(xticks=np.arange(len(policies)), xticklabels=[p.replace("degree_", "") for p in policies], title=dataset, ylabel="Arriving-node accuracy (%)", ylim=(0, 100))
        ax.legend()
    fig.suptitle("Full batch, all edges; error bars: seed standard deviation")
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)


def plot_subgroups(root, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    datasets = sorted({r["dataset"] for r in rows})
    if not datasets:
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        if root.name == "arrival":
            styles = [("singleton", False, "cs_autoscale", "C&S: singleton"),
                      ("batch", False, "cs_autoscale", "C&S: batch, no new-new edges"),
                      ("batch", True, "cs_autoscale", "C&S: batch, new-new edges"),
                      ("batch", True, "base", "MLP")]
            for protocol, edges, variant, label in styles:
                chosen = sorted([r for r in rows if r["dataset"] == dataset and r["cohort"] == "arriving_matched" and r["group"] == "all"
                                 and r["protocol"] == protocol and r["arriving_edges"] == edges and r["variant"] == variant], key=lambda r: r["retention"])
                if chosen:
                    ax.errorbar([100 * r["retention"] for r in chosen], [100 * r["accuracy_mean"] for r in chosen],
                                yerr=[100 * r["accuracy_std"] for r in chosen], marker="o", capsize=2, label=label)
            ax.set(xlabel="Retained arrival-to-existing edges (%)", xticks=[0, 25, 100])
        else:
            for policy in ["random", "degree_weighted", "degree_coverage"]:
                chosen = sorted([r for r in rows if r["dataset"] == dataset and r["policy"] == policy and r["cohort"] == "arriving_all"
                                 and r["group"].startswith("degree_q") and r["variant"] == "cs_autoscale"], key=lambda r: r["group"])
                chosen = [r for r in chosen if r["accuracy_mean"] is not None]
                if chosen:
                    ax.errorbar([int(r["group"][-1]) for r in chosen], [100 * r["accuracy_mean"] for r in chosen],
                                yerr=[100 * r["accuracy_std"] for r in chosen], marker="o", capsize=2, label=policy)
            ax.set(xlabel="Degree group (cutoffs from existing graph)", xticks=[1, 2, 3, 4])
        ax.set(title=dataset, ylabel="Arriving-node accuracy (%)", ylim=(0, 100))
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "subgroups.png", dpi=160)
    plt.close(fig)

