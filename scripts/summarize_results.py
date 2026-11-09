"""Generate a compact project overview from the completed experiment artifacts."""
from pathlib import Path
import csv
import xml.etree.ElementTree as ET

from correct_smooth.utils import read_json


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    root = Path("runs")
    assert read_json(root / "base/reproduction_status.json")["completed"]
    for stage in ["arrival", "degree"]:
        assert read_json(root / stage / "status.json")["completed"]
    assert read_json(root / "base/audit_status.json")["passed"]
    assert read_json(root / "extension_audit.json")["passed"]
    assert read_json(root / "diagnostic_refresh.json")["passed"]
    tests = ET.parse(root / "validation/tests.xml").getroot().findall("testsuite")
    assert all(int(s.attrib.get("failures", 0)) + int(s.attrib.get("errors", 0)) == 0 for s in tests)
    count = sum(int(s.attrib["tests"]) for s in tests)
    base = read_csv(root / "base/summary.csv")
    degree = read_csv(root / "degree/summary.csv")
    rows = []

    def display(row):
        return f"{100 * float(row['accuracy_mean']):.2f} +/- {100 * float(row['accuracy_std']):.2f}"

    for title, source, filters in [
        ("Base reproduction: spectral MLP + C&S", base, dict(model="mlp_spectral", variant="cs_autoscale", label_access="train")),
        ("Arrivals: raw MLP, random labels", degree, dict(policy="random", variant="base", cohort="arriving_all", group="all")),
        ("Arrivals: raw MLP + C&S, random labels", degree, dict(policy="random", variant="cs_autoscale", cohort="arriving_all", group="all")),
        ("Arrivals: C&S, degree-weighted labels", degree, dict(policy="degree_weighted", variant="cs_autoscale", cohort="arriving_all", group="all")),
        ("Arrivals: C&S, degree-coverage labels", degree, dict(policy="degree_coverage", variant="cs_autoscale", cohort="arriving_all", group="all")),
    ]:
        selected = {r["dataset"]: r for r in source if all(r.get(k) == v for k, v in filters.items())}
        assert all(int(selected[d]["accuracy_runs"]) == 10 for d in ["Cora", "PubMed"])
        rows.append(f"| {title} | {display(selected['Cora'])} | {display(selected['PubMed'])} |")
    lines = ["# Project results", "", f"All three stages completed on both datasets, with 10 seeds each. {count} tests passed; 80 base predictors and 60 extension policy runs passed their audits.", "",
             "Accuracy in percent, mean +/- sample standard deviation:", "", "| Experiment | Cora | PubMed |", "|---|---:|---:|", *rows, "",
             "The base reproduction uses the paper's 60/20/20 split and spectral features. Extensions use raw features and label 60% of the existing graph after withholding 20% of nodes. Their primary protocol is one full arrival batch with all incident edges. These rows are different experimental settings, not a controlled estimate of the cost of induction.", "",
             "## Label-placement comparison", "", "Paired accuracy difference from random labeling, in percentage points:", "",
             "| Dataset | Policy | Difference | Paired 95% CI |", "|---|---|---:|---:|"]
    comparisons = [r for r in read_csv(root / "degree/paired_policy_comparisons.csv")
                   if r["cohort"] == "arriving_all" and r["group"] == "all" and r["variant"] == "cs_autoscale"]
    for row in comparisons:
        lines.append(f"| {row['dataset']} | {row['policy']} | {100 * float(row['mean']):+.2f} | [{100 * float(row['ci95_low']):+.2f}, {100 * float(row['ci95_high']):+.2f}] |")
    if all(float(r["ci95_low"]) <= 0 <= float(r["ci95_high"]) for r in comparisons):
        lines += ["", "Neither alternative demonstrates a clear overall accuracy advantage over random labeling at this dense budget in these experiments."]
    lines += ["", "## Connectivity and homophily", "",
              "The arrival study tests independent singleton episodes versus full batches, 0/25/100% retention of edges to existing nodes, and availability of edges between arriving nodes. Comparisons use the same 200 sampled arrivals per seed; full-batch results also score every arrival.", "",
              "Mean node-homophily/C&S-error Spearman correlation for arriving nodes under the full-batch, all-edges protocol:", ""]
    correlations = [r for r in read_csv(root / "arrival/correlation_summary.csv") if r["cohort"] == "arriving_all" and r["group"] == "all"
                    and r["target"] == "cs_error" and r["protocol"] == "batch" and r["retention"] == "1.0" and r["arriving_edges"] == "True"]
    for row in correlations:
        lines.append(f"- {row['dataset']}: {float(row['mean']):.3f}")
    lines += ["", "These are descriptive associations. Per-degree-group correlations, before/after graph homophily, edge-type homophily, isolated cases, and labeled-neighbor coverage are saved separately. Arrivals are simulated, not chronological; conclusions apply to these graphs and protocols.", "",
              "## Detailed artifacts", "", "- [Base reproduction](base/REPORT.md), [comparison plot](base/reproduction.png).",
              "- [Arrival results](arrival/REPORT.md), [connectivity comparison](arrival/subgroups.png).",
              "- [Degree-selection results](degree/REPORT.md), [degree-group comparison](degree/subgroups.png).",
              "- Each stage's summary.csv contains accuracy, macro-F1, paired gains and confidence intervals; per-seed directories contain masks, parameters, predictions, and diagnostics.",
              "- [Setup and execution instructions](../README.md).", ""]
    if (root / "label_budget_study/REPORT.md").exists():
        lines += ["## Follow-up study", "", "[Lower label budgets (30% and 10%), correction versus smoothing, and measured CPU/GPU runtimes](label_budget_study/REPORT.md).", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(root / "RESULTS.md")


if __name__ == "__main__":
    main()

