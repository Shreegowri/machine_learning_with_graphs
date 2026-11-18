# Project results

All three stages completed on both datasets, with 10 seeds each. 17 tests passed; 80 base predictors and 60 extension policy runs passed their audits.

Accuracy in percent, mean +/- sample standard deviation:

| Experiment | Cora | PubMed |
|---|---:|---:|
| Base reproduction: spectral MLP + C&S | 88.21 +/- 1.08 | 89.70 +/- 0.56 |
| Arrivals: raw MLP, random labels | 72.86 +/- 1.67 | 86.74 +/- 0.53 |
| Arrivals: raw MLP + C&S, random labels | 86.16 +/- 2.17 | 88.61 +/- 0.57 |
| Arrivals: C&S, degree-weighted labels | 85.87 +/- 2.06 | 88.55 +/- 0.80 |
| Arrivals: C&S, degree-coverage labels | 85.76 +/- 1.76 | 88.50 +/- 0.93 |

The base reproduction uses the paper's 60/20/20 split and spectral features. Extensions use raw features and label 60% of the existing graph after withholding 20% of nodes. Their primary protocol is one full arrival batch with all incident edges. These rows are different experimental settings, not a controlled estimate of the cost of induction.

## Label-placement comparison

Paired accuracy difference from random labeling, in percentage points:

| Dataset | Policy | Difference | Paired 95% CI |
|---|---|---:|---:|
| Cora | degree_coverage | -0.41 | [-1.54, +0.73] |
| Cora | degree_weighted | -0.30 | [-1.27, +0.68] |
| PubMed | degree_coverage | -0.11 | [-0.51, +0.29] |
| PubMed | degree_weighted | -0.06 | [-0.31, +0.19] |

Neither alternative demonstrates a clear overall accuracy advantage over random labeling at this dense budget in these experiments.

## Connectivity and homophily

The arrival study tests independent singleton episodes versus full batches, 0/25/100% retention of edges to existing nodes, and availability of edges between arriving nodes. Comparisons use the same 200 sampled arrivals per seed; full-batch results also score every arrival.

Mean node-homophily/C&S-error Spearman correlation for arriving nodes under the full-batch, all-edges protocol:

- Cora: -0.472
- PubMed: -0.344

These are descriptive associations. Per-degree-group correlations, before/after graph homophily, edge-type homophily, isolated cases, and labeled-neighbor coverage are saved separately. Arrivals are simulated, not chronological; conclusions apply to these graphs and protocols.

## Detailed artifacts

- [Base reproduction](base/REPORT.md), [comparison plot](base/reproduction.png).
- [Arrival results](arrival/REPORT.md), [connectivity comparison](arrival/subgroups.png).
- [Degree-selection results](degree/REPORT.md), [degree-group comparison](degree/subgroups.png).
- Each stage's summary.csv contains accuracy, macro-F1, paired gains and confidence intervals; per-seed directories contain masks, parameters, predictions, and diagnostics.
- [Setup and execution instructions](../README.md).

## Follow-up study

[Lower label budgets (30% and 10%), correction versus smoothing, and measured CPU/GPU runtimes](label_budget_study/REPORT.md).
