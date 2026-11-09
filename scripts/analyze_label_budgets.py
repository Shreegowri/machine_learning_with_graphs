"""Audit and summarize the prespecified 60/30/10% training-label experiment."""
from pathlib import Path
import csv

import numpy as np

from correct_smooth.data import load_graph
from correct_smooth.evaluation import classification, mean_ci
from correct_smooth.propagation import correct, normalize, residuals, smooth
from correct_smooth.utils import read_json, write_csv, write_json


ROOTS = {60: Path("runs"), 30: Path("runs/budget_30"), 10: Path("runs/budget_10")}
POLICIES = ["random", "degree_weighted", "degree_coverage"]


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    destination = Path("runs/label_budget_study")
    summaries, comparisons, audits, ablations = [], [], [], []
    for budget, root in ROOTS.items():
        status = read_json(root / "degree/status.json")
        assert status["completed"] and status["datasets"] == ["Cora", "PubMed"] and status["seeds"] == list(range(10))
        selected = [r for r in csv_rows(root / "degree/summary.csv") if r["cohort"] == "arriving_all" and r["group"] == "all"
                    and r["protocol"] == "batch" and r["retention"] == "1.0" and r["arriving_edges"] == "True"]
        assert len(selected) == 12 and all(int(r["accuracy_runs"]) == 10 for r in selected)
        summaries.extend({"training_label_percent_existing": budget, **r} for r in selected)
        comparisons.extend({"training_label_percent_existing": budget, **r}
                           for r in csv_rows(root / "degree/paired_policy_comparisons.csv")
                           if r["cohort"] == "arriving_all" and r["group"] == "all")
    for dataset in ["Cora", "PubMed"]:
        graph = load_graph(dataset)
        for seed in range(10):
            relative = Path(dataset) / f"seed_{seed:03d}"
            with np.load(ROOTS[60] / "degree" / relative / "partition.npz") as original:
                reference = {k: original[k] for k in original.files}
            for budget, root in ROOTS.items():
                directory = root / "degree" / relative
                with np.load(directory / "partition.npz") as archive:
                    part = {k: archive[k] for k in archive.files}
                for field in ["existing", "arriving", "validation", "test", "candidates", "query"]:
                    np.testing.assert_array_equal(part[field], reference[field])
                old = graph.induced(part["existing"])
                assert read_json(directory / "configuration.json")["existing_graph_sha256"] == old.digest
                for policy in POLICIES:
                    with np.load(directory / policy / "labels.npz") as labels:
                        train = labels["local_train"]
                        assert len(train) == round(budget / 100 * old.n)
                        np.testing.assert_array_equal(np.bincount(old.y[train], minlength=graph.classes), part["quotas"])
                        np.testing.assert_array_equal(labels["global_train"], old.node_ids[train])
                        assert not np.intersect1d(train, np.concatenate([part["validation"], part["test"]])).size
                        audits.append({"dataset": dataset, "seed": seed, "budget_percent": budget, "policy": policy,
                                       "training_labels": len(train), "validation_labels": len(part["validation"]),
                                       "existing_nodes": old.n, "mean_training_degree": float(old.degree[train].mean())})
                # Controlled remove-correction ablation: retain the selected C&S
                # smoothing alpha and iteration count. S-only is not separately tuned.
                with np.load(directory / "random/labels.npz") as labels:
                    train = labels["local_train"]
                with np.load(directory / "random/batch_retention_1_newedges_1/predictions.npz") as predictions:
                    ids, base, cached_cs = predictions["original_node_ids"], predictions["base"], predictions["cs"]
                params = read_json(directory / "selected_parameters.json")["parameters"]
                adjacency = graph.adjacency[ids][:, ids].tocsr()
                operator = normalize(adjacency)
                arriving = np.arange(old.n, len(ids))
                initial_error = residuals(base, train, old.y[train])
                assert not initial_error[arriving].any()
                corrected = correct(base, train, old.y[train], operator, params["correction_alpha"], params["steps"])
                cs = smooth(corrected, train, old.y[train], operator, params["smoothing_alpha"], params["steps"])
                smooth_only = smooth(base, train, old.y[train], operator, params["smoothing_alpha"], params["steps"])
                np.testing.assert_allclose(cs, cached_cs, atol=2e-6)
                fraction = float(np.mean(np.max(np.abs(corrected[arriving] - base[arriving]), axis=1) > 1e-7))
                for variant, scores in [("mlp", base), ("smooth_only", smooth_only), ("correct_and_smooth", cs)]:
                    ablations.append({"dataset": dataset, "seed": seed, "budget_percent": budget, "variant": variant,
                                      "fraction_arrivals_with_nonzero_estimated_correction": fraction,
                                      **classification(scores, graph.y[ids], arriving, graph.classes)})
    ablation_summary = []
    for dataset in ["Cora", "PubMed"]:
        for budget in ROOTS:
            selected = [r for r in ablations if r["dataset"] == dataset and r["budget_percent"] == budget]
            c = {r["seed"]: r for r in selected if r["variant"] == "correct_and_smooth"}
            s = {r["seed"]: r for r in selected if r["variant"] == "smooth_only"}
            differences = [c[seed]["accuracy"] - s[seed]["accuracy"] for seed in range(10)]
            ablation_summary.append({"dataset": dataset, "budget_percent": budget,
                                     "cs_mean_accuracy": float(np.mean([r["accuracy"] for r in c.values()])),
                                     "smooth_only_mean_accuracy": float(np.mean([r["accuracy"] for r in s.values()])),
                                     "fraction_arrivals_with_nonzero_estimated_correction": float(np.mean([r["fraction_arrivals_with_nonzero_estimated_correction"] for r in c.values()])),
                                     **{f"cs_minus_smooth_{k}": v for k, v in mean_ci(differences).items()}})
    write_csv(destination / "accuracy_summary.csv", summaries)
    write_csv(destination / "paired_policy_comparisons.csv", comparisons)
    write_csv(destination / "label_budget_audit.csv", audits)
    write_csv(destination / "correction_ablation_runs.csv", ablations)
    write_csv(destination / "correction_ablation_summary.csv", ablation_summary)
    write_json(destination / "audit.json", {"passed": True, "budget_percentages": list(ROOTS), "policy_runs_checked": len(audits),
                                           "arrival_validation_test_masks_identical_across_budgets": True,
                                           "same_class_quotas_across_policies_within_each_budget": True,
                                           "training_label_sets_are_not_required_to_be_nested_across_budgets": True,
                                           "initial_arrival_residuals_are_zero": True,
                                           "saved_cs_predictions_reproduced": True})
    lines = ["# Label budget study", "", "Ten seeds per dataset and training-label budget. Raw-feature MLP + Autoscale C&S; all arriving nodes in one batch, all incident edges available.", "",
             "Arrival/validation/test partitions, class-proportion rules, architecture, and training schedule are fixed. C&S settings are selected using existing-node validation under random labeling at each budget, then frozen across policies within that budget. Validation labels remain 10% of existing nodes, additional to the training budget, and never seed C&S.", "",
             "## Arriving-node accuracy", "", "Mean test accuracy (%); full standard deviations, macro-F1, and paired intervals are in the CSV files.", "",
             "| Dataset | Training labels (% existing) | Label count | MLP, random | C&S, random | C&S, degree weighted | C&S, degree coverage |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in ["Cora", "PubMed"]:
        for budget in ROOTS:
            def value(policy, variant):
                r = next(x for x in summaries if x["dataset"] == dataset and x["training_label_percent_existing"] == budget and x["policy"] == policy and x["variant"] == variant)
                return f"{100 * float(r['accuracy_mean']):.2f}"
            label_count = next(r["training_labels"] for r in audits if r["dataset"] == dataset and r["budget_percent"] == budget)
            lines.append(f"| {dataset} | {budget} | {label_count} | {value('random', 'base')} | {value('random', 'cs_autoscale')} | {value('degree_weighted', 'cs_autoscale')} | {value('degree_coverage', 'cs_autoscale')} |")
    lines += ["", "## Policy differences", "", "Difference = mean over paired seeds of (policy C&S accuracy - random-policy C&S accuracy). Values and intervals below are percentage points; intervals are exploratory, unadjusted 95% Student-t intervals over ten seeds.", "",
              "| Dataset | Budget (%) | Policy | Difference | Paired 95% interval |", "|---|---:|---|---:|---:|"]
    for r in comparisons:
        if r["variant"] == "cs_autoscale":
            lines.append(f"| {r['dataset']} | {r['training_label_percent_existing']} | {r['policy']} | {100 * float(r['mean']):+.2f} | [{100 * float(r['ci95_low']):+.2f}, {100 * float(r['ci95_high']):+.2f}] |")
    lines += ["", "## Can arriving nodes receive correction?", "", "Yes. Their initial residual is zero, but residuals observed at labeled training nodes propagate to them. An arriving node's ground-truth label is used only after prediction for evaluation.", "",
              "The following matched-parameter ablation removes correction while keeping the same smoothing setting selected for C&S. It tests the contribution of that correction step; it is not an independently tuned competition against smoothing-only. A nonzero estimated correction below means a maximum absolute score change exceeding 1e-7.", "",
              "| Dataset | Budget (%) | Smoothing only | C&S | C&S minus smoothing (pp) | Fraction of arrivals receiving a nonzero estimated correction |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in ablation_summary:
        lines.append(f"| {r['dataset']} | {r['budget_percent']} | {100 * r['smooth_only_mean_accuracy']:.2f} | {100 * r['cs_mean_accuracy']:.2f} | {100 * r['cs_minus_smooth_mean']:+.2f} | {100 * r['fraction_arrivals_with_nonzero_estimated_correction']:.1f}% |")
    hardware = read_json("runs/device_benchmark/latest.json")
    lines += ["", "## Measured compute cost", "", f"Hardware: {hardware['cpu_name']} ({hardware['threads_used']} CPU threads used) and {hardware['gpu_name']}. Median of three fresh fits, 300 epochs each, at the original 60% training-label budget. Per-epoch validation is included; imports, data loading and setup are excluded.", "",
              "| Dataset | CPU training (s) | GPU training (s) | C&S post-processing on CPU (s) |", "|---|---:|---:|---:|"]
    for dataset in ["Cora", "PubMed"]:
        cpu = next(r for r in hardware["summary"] if r["dataset"] == dataset and r["device"] == "cpu")
        gpu = next(r for r in hardware["summary"] if r["dataset"] == dataset and r["device"] == "cuda:0")
        lines.append(f"| {dataset} | {cpu['median_training_seconds']:.2f} | {gpu['median_training_seconds']:.2f} | {cpu['median_cs_cpu_seconds']:.3f} |")
    lines += ["", "Whole experiment time additionally includes hyperparameter grids, seeds, arrival episodes, diagnostic calculations and output files. The current SciPy C&S implementation runs on CPU regardless of the MLP training device.",
              "", "These budgets are an additional full-batch study. Intermediate-size arrival batches have not been run; the earlier arrival study compared independent singletons with all arrivals at once.", ""]
    (destination / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    plot_budgets(destination, summaries)
    print(destination / "REPORT.md", flush=True)


def plot_budgets(destination, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dataset in zip(axes, ["Cora", "PubMed"]):
        for policy in POLICIES:
            selected = sorted([r for r in rows if r["dataset"] == dataset and r["policy"] == policy and r["variant"] == "cs_autoscale"], key=lambda r: r["training_label_percent_existing"])
            ax.errorbar([r["training_label_percent_existing"] for r in selected], [100 * float(r["accuracy_mean"]) for r in selected],
                        yerr=[100 * float(r["accuracy_std"]) for r in selected], marker="o", capsize=3, label=policy)
        ax.set(title=dataset, xlabel="Training labels (% of existing nodes)", ylabel="Arriving-node C&S accuracy (%)", xticks=[10, 30, 60], ylim=(0, 100))
        ax.legend(fontsize=8)
    fig.suptitle("Full-batch arrivals, all edges; error bars: seed standard deviation")
    fig.tight_layout()
    fig.savefig(destination / "accuracy_by_budget.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

