# Correct & Smooth for newly arriving nodes

Six fixed graphs, 100 class-stratified splits per graph and six training budgets. Every comparison of label policies uses identical test nodes, training counts and class quotas. The 15 arrival protocols are crossed with every budget and policy. Class labels are used to construct the retrospective sampling masks. The models use training labels for fitting and propagation, validation labels for selection, and test labels for scoring only.

At 30% random training labels and full visibility, the mean C&S gain over its own MLP ranged from +0.00 points on RomanEmpire to +52.96 on Rice31. The lowest random-label budgets supported under the one-point accuracy margin were Cora 60%, PubMed 40%, AmazonPhoto 40%, RomanEmpire 50%, AmazonRatings 60%, Rice31 60%. These are percentages of the existing nodes and apply to the full-batch, all-edges condition.

The proposal’s connectivity hypothesis is supported in specific settings. For example, on Rice31 the feature-only MLP predicts graduation year from academic majors at 27.07% accuracy. Adding the friendship graph and training labels brings this to 80.03%. That large gain is relative to this weak feature baseline. On Roman Empire the validated MLP already supplies the final predictions at this budget. The hypothesis that balancing degree coverage improves **overall arrival accuracy** received no multiplicity-adjusted support in the primary comparisons. The subgroup results address a separate question about which arrivals were helped or harmed.

## How much labeling buys good accuracy?

The table gives C&S arrival accuracy (%) with random training labels, all arrivals together and all edges visible. Each entry is mean ± split SD over 100 splits. The final column gives the paired accuracy gain over the same MLP at 30% labels with its 95% Monte Carlo interval in percentage points. The [split variability table](results/split_variability.csv) also reports the observed 5th and 95th percentiles and the Monte Carlo uncertainty in the mean.

| Dataset | 10% labels | 20% labels | 30% labels | 40% labels | 50% labels | 60% labels | 30% C&S − MLP [95% CI] |
|---|---|---|---|---|---|---|---|
| Cora | 79.30 ± 2.37 | 83.38 ± 1.72 | 85.06 ± 1.50 | 85.86 ± 1.50 | 86.76 ± 1.40 | 87.50 ± 1.22 | +15.73 [+15.33, +16.12] |
| PubMed | 84.81 ± 0.66 | 85.86 ± 0.76 | 86.20 ± 0.65 | 86.58 ± 0.55 | 87.00 ± 0.61 | 87.30 ± 0.58 | +1.38 [+1.26, +1.50] |
| AmazonPhoto | 91.26 ± 0.80 | 91.97 ± 0.83 | 92.15 ± 0.85 | 92.57 ± 0.70 | 92.80 ± 0.72 | 93.07 ± 0.64 | +2.82 [+2.65, +2.98] |
| RomanEmpire | 60.86 ± 0.74 | 63.18 ± 0.66 | 64.43 ± 0.61 | 64.98 ± 0.62 | 65.41 ± 0.52 | 65.77 ± 0.49 | +0.00 [+0.00, +0.00] |
| AmazonRatings | 40.02 ± 1.00 | 42.66 ± 0.98 | 44.42 ± 1.01 | 45.28 ± 0.89 | 46.22 ± 0.82 | 47.07 ± 0.78 | +4.94 [+4.74, +5.13] |
| Rice31 | 67.90 ± 11.12 | 77.36 ± 8.15 | 80.03 ± 6.21 | 83.13 ± 4.68 | 84.68 ± 3.42 | 86.21 ± 2.79 | +52.96 [+51.71, +54.21] |

Budgets are percentages of existing nodes. Class-proportional random sampling at 30% training plus 10% existing validation uses labels for about 32% of the original graph. Test labels on both cohorts are needed to conduct the benchmark. The three class-controlled policies additionally assume access to classes when designing masks.

![Budget curves](results/figures/budget.png)

We defined a loss of at most **one percentage point** relative to 60% with the same policy as acceptable. Below is the lowest tested budget for which that budget and every higher one cleared the simultaneous one-sided lower bound. A value of 60% means no lower qualifying sequence was established. The bounds account for 90 comparisons. An application with an absolute minimum accuracy should also check the accuracy levels above. See [all paired budget differences](results/budget_vs_60.csv).

| Dataset | Random | Degree weighted | Degree coverage |
|---|---|---|---|
| Cora | 60% | 60% | 60% |
| PubMed | 40% | 50% | 40% |
| AmazonPhoto | 40% | 40% | 40% |
| RomanEmpire | 50% | 40% | 50% |
| AmazonRatings | 60% | 60% | 60% |
| Rice31 | 60% | 60% | 60% |

For example, going from 60% to 50% on Cora cost 0.74 points on average. The simultaneous bound allows a loss of 1.17 points. That uncertainty explains the 60% entry. An absolute target gives a different answer: Amazon Photo already averaged 91.26% at 10% labels.

### How do the budgets change with a one-SD margin?

In this post-hoc sensitivity analysis, a lower budget qualifies on its mean when its arrival accuracy is at least the 60% mean minus one split-to-split standard deviation. Each policy has its own 60% reference on each graph. Both quantities come from the same 100 splits. Only losses matter, so any improvement also qualifies.

Each policy cell gives two percentages. The first is the lowest budget that qualifies on the observed means. The second is the lowest budget supported after allowing for uncertainty in the paired mean difference and in the reference SD. Both require every higher tested budget to qualify. A supported value of 60% means the comparisons did not establish a lower budget under this rule.

| Dataset | 60% random mean ± SD (%) | Random (mean / supported) | Degree weighted (mean / supported) | Degree coverage (mean / supported) |
|---|---|---|---|---|
| Cora | 87.50 ± 1.22 | 50% / 60% | 40% / 60% | 40% / 60% |
| PubMed | 87.30 ± 0.58 | 50% / 50% | 50% / 50% | 50% / 60% |
| AmazonPhoto | 93.07 ± 0.64 | 40% / 50% | 40% / 50% | 40% / 50% |
| RomanEmpire | 65.77 ± 0.49 | 50% / 60% | 50% / 60% | 50% / 60% |
| AmazonRatings | 47.07 ± 0.78 | 60% / 60% | 60% / 60% | 60% / 60% |
| Rice31 | 86.21 ± 2.79 | 50% / 60% | 40% / 60% | 40% / 60% |

On Cora, the random-policy cutoff was 86.28%. At 50% labels, the observed mean was 86.76%. That clears the cutoff by 0.48 points. The uncertainty-adjusted lower bound on that excess was -0.09 points, which explains why the supported entry is 60%.

A direct substitution of the observed SD for the one-point margin in the original calculation treats the SD as fixed. On Cora at 50% random labels that gives a lower bound of +0.05 points above the floor. Accounting for uncertainty in the SD matters for this borderline decision. The CSV includes both bounds.

On Rice31, degree-weighted placement at 60% had a lower mean and a larger SD than random placement. Its one-SD floor was 80.68%, compared with 83.42% for random. A policy can therefore qualify against its own reference at a smaller budget while delivering lower absolute accuracy. The direct placement comparisons below use a common test cohort at equal budgets.

The supported budgets use approximate one-sided 95% simultaneous lower bounds across 90 comparisons. Leaving out one paired split at a time lets the estimated margin and the accuracy difference vary together. The original one-point rule measures an absolute loss. The one-SD rule measures loss relative to variability on this benchmark. [All one-SD cutoffs and paired bounds](results/budget_vs_60_one_sd.csv) · [Statistical design](DESIGN.md#one-sd-sensitivity-analysis).

The [budgets under partial and missing connectivity](results/figures/budget_and_edges.png) show how the label curves change when arrivals have less graph information. Each line uses identical targets. Macro-F1, accuracy, split standard deviations and intervals for arriving and existing nodes are in the [performance table](results/performance.csv).

At the 30% random budget, the same inference run also scored a fixed set of existing test nodes. Below, each arrival degree group uses cutoffs fitted on the existing graph and the arrival’s degree in the observed episode. Percentages are mean accuracies across splits with eligible nodes. Repeated degree cutoffs can leave a group empty.

| Dataset | Existing test (%) | Arrivals (%) | Arrival Q1 (%) | Q2 (%) | Q3 (%) | Q4 (%) |
|---|---|---|---|---|---|---|
| Cora | 85.15 | 85.06 | 80.36 | 84.62 | 86.68 | 86.57 |
| PubMed | 86.33 | 86.20 | 84.66 | undefined | 87.71 | 87.34 |
| AmazonPhoto | 92.06 | 92.15 | 85.80 | 91.85 | 94.21 | 94.81 |
| RomanEmpire | 64.32 | 64.43 | 73.76 | undefined | 64.99 | 45.27 |
| AmazonRatings | 44.09 | 44.42 | undefined | 46.20 | 39.42 | 43.43 |
| Rice31 | 80.56 | 80.03 | 71.31 | 82.56 | 83.66 | 80.78 |

## Does degree-based placement help?

Mean paired differences from random labels at the same 30% training count are in percentage points. Intervals are ordinary paired 95% intervals. Holm-adjusted tests in the full [placement table](results/placement_effects.csv) cover all 72 primary policy comparisons.

| Dataset | Degree weighted − random [95% CI] | Coverage − random [95% CI] |
|---|---|---|
| Cora | -0.56 [-0.96, -0.17] | -0.18 [-0.61, +0.25] |
| PubMed | -0.25 [-0.35, -0.14] | -0.09 [-0.19, +0.01] |
| AmazonPhoto | -0.25 [-0.40, -0.10] | -0.20 [-0.36, -0.04] |
| RomanEmpire | -0.17 [-0.32, -0.02] | -0.23 [-0.35, -0.10] |
| AmazonRatings | -0.63 [-0.87, -0.39] | -1.25 [-1.47, -1.03] |
| Rice31 | +0.05 [-1.58, +1.68] | -1.06 [-2.99, +0.87] |

Of 72 comparisons over all budgets, 0 favored degree-based placement and 25 favored random placement after Holm adjustment. 3 adjusted differences had a mean magnitude of at least one point. For degree weighted, the largest mean change was +0.05 points on Rice31 at 30%, and the smallest was -4.07 on Rice31 at 10%. For degree coverage, the largest mean change was -0.05 points on Cora at 40%, and the smallest was -3.68 on Rice31 at 10%. These extremes summarize the evaluated grid. The headline comparison was defined on all arrivals and all edges.

Weighted selection favors higher existing degree at every within-class draw. Coverage instead balances counts across the existing graph’s degree bands within each class until capacity runs out. A discrete degree distribution can produce empty bands. The [degree sampling measurements](results/selection_degrees.csv) quantify how far the policies actually moved the selected degrees. [Degree-stratified accuracy and denominators](results/subgroup_accuracy.csv) show who gained or lost.

The [paired policy differences within arrival degree groups](results/degree_group_effects.csv) use the same held-out nodes in each comparison and report each group’s sample size. These exploratory intervals help distinguish subgroup changes from changes in overall accuracy.

On Amazon Photo at the 30% budget, favoring higher-degree training nodes moved the lowest-degree arrivals’ accuracy by -1.21 points relative to random placement, while the highest-degree arrivals changed by +0.17 points. The small overall change hides the larger loss in the least-connected group.

Placement changes both which examples train the MLP and which nodes supply residuals and labels to C&S. The paired policy differences include both paths. The [within-protocol comparison](results/conditional_effects.csv) separates the change in MLP accuracy from the change in the additional C&S gain, without claiming those components are independent causal effects.

![Placement effects](results/figures/placement.png)

## How does arrival connectivity change the result?

These comparisons use random 30% training labels and the same 32 test arrivals per split. Rows compare mean C&S accuracy (%) in independent reset-to-existing episodes. In the last column, a positive paired difference favors the full batch over batches of 16 at 25% cross-edge visibility, allowing peer edges in both. Other conditions are in the [paired protocol table](results/protocol_contrasts.csv).

| Dataset | Isolated | All, peer edges only | One, 25% cross | 16, 25% cross + peers | All, 25% cross + peers | All − 16 [95% CI] |
|---|---|---|---|---|---|---|
| Cora | 68.97 | 73.31 | 75.88 | 75.81 | 79.16 | +3.34 [+2.46, +4.23] |
| PubMed | 85.66 | 85.97 | 85.69 | 85.69 | 86.41 | +0.72 [+0.18, +1.25] |
| AmazonPhoto | 89.44 | 91.62 | 91.62 | 91.62 | 92.34 | +0.72 [+0.29, +1.15] |
| RomanEmpire | 59.91 | 59.91 | 59.91 | 59.91 | 59.91 | +0.00 [+0.00, +0.00] |
| AmazonRatings | 39.19 | 40.69 | 44.66 | 44.59 | 44.59 | +0.00 [-0.94, +0.94] |
| Rice31 | 26.28 | 26.91 | 68.34 | 68.62 | 71.94 | +3.31 [+2.53, +4.09] |

With both edge types absent the raw MLP supplies the top class. With peer edges only, no training residual reaches the batch, but smoothing can combine the peers’ feature scores. Cross edges allow paths to labeled existing nodes. Episodes simulate arrivals on all six fixed graph snapshots. A matched-panel estimate answers a different question from accuracy on every arrival, especially for the 18-class Roman Empire panel.

On Cora, switching on only peer edges at zero cross connectivity changed full-batch accuracy by +4.34 points on the common panel. On Roman Empire the corresponding change was +0.00. These estimates refer to the same observation rule and target-node sample in each graph.

On Roman Empire at the 30% budget, existing-node validation selected zero correction and zero smoothing in 100 of 100 splits. In those splits C&S has the same arrival decisions as its MLP in every protocol. This directly explains a small or absent C&S gain there without attributing it solely to that graph's global homophily. [Selected propagation strengths](results/propagation_choices.csv).

The [conditional effects](results/conditional_effects.csv) give paired policy and budget comparisons for every protocol and cohort. The [interactions](results/effect_interactions.csv) compare how those differences change with edge visibility or label budget. Their intervals are exploratory.

![Arrival protocols](results/figures/arrival_protocols.png)

## Where does homophily matter?

These descriptive results use random 30% training labels, all arrivals together, 25% cross-edge retention and peer edges present. Edge homophily is the fraction of observed edges joining equal classes. Before and after refer to the whole visible graph. The existing–existing edge block is preserved exactly. The last two columns correlate node homophily with a 0/1 C&S error among held-out nodes, first within each split and then averaged over splits.

| Dataset | Existing graph h | Expanded graph h | Old–new h | New–new h | Arrival ρ(h,error) | Existing-test ρ(h,error) |
|---|---|---|---|---|---|---|
| Cora | 0.8092 | 0.8094 | 0.8094 | 0.8106 | -0.475 | -0.479 |
| PubMed | 0.8031 | 0.8026 | 0.8007 | 0.7992 | -0.389 | -0.376 |
| AmazonPhoto | 0.8255 | 0.8264 | 0.8298 | 0.8350 | -0.282 | -0.306 |
| RomanEmpire | 0.0469 | 0.0469 | 0.0466 | 0.0468 | +0.118 | +0.151 |
| AmazonRatings | 0.3799 | 0.3802 | 0.3818 | 0.3823 | -0.331 | -0.471 |
| Rice31 | 0.5537 | 0.5534 | 0.5523 | 0.5507 | -0.423 | -0.435 |

Negative ρ means nodes with more same-class neighbors tended to make fewer errors. Isolates have undefined node homophily and are counted separately. Ground-truth classes enter these measurements only during evaluation. The [within-degree correlations](results/node_error_correlations.csv) also compare homophily with the MLP’s errors and the paired gain. These associations do not establish what would happen if a single edge or a node's class were changed. Random, class-blind edge thinning can leave global homophily almost unchanged while changing which individual nodes have usable neighbors.

The largest absolute mean change in whole-graph homophily in this setting was 0.090 percentage points. Local homophily–error correlations ranged from -0.475 on Cora to +0.118 on RomanEmpire. A global class-agreement rate alone is insufficient to tell where the errors occurred.

![Local homophily and error](results/figures/local_homophily.png)

Within communities, the table compares internal and boundary class agreement and gives the community-level Spearman correlation between internal homophily and arrival error. Louvain uses the existing topology, with arrival membership assigned from old neighbors. Rice additionally uses recorded residential affiliation, withheld from the predictor. Correlations use groups with at least five test arrivals and defined internal homophily. Community counts and unassigned arrivals vary by split.

| Dataset / groups | Eligible groups per split | Internal h | Boundary h | Mean community ρ(h,error) |
|---|---|---|---|---|
| Cora / louvain | 17.0 | 0.825 | 0.626 | -0.667 |
| PubMed / louvain | 29.6 | 0.811 | 0.765 | -0.568 |
| AmazonPhoto / louvain | 14.2 | 0.887 | 0.344 | -0.702 |
| RomanEmpire / louvain | 53.0 | 0.050 | 0.050 | +0.054 |
| AmazonRatings / louvain | 158.6 | 0.380 | 0.395 | -0.397 |
| Rice31 / louvain | 9.8 | 0.555 | 0.551 | -0.492 |
| Rice31 / observed | 9.0 | 0.563 | 0.545 | -0.238 |

Internal and boundary fractions pool edge endpoint counts across eligible groups within a split. A boundary edge leads outside the group, including to an endpoint whose residence or Louvain assignment is unknown. An edge between two eligible groups contributes to both boundary counts. On Rice the detected-community and recorded-residence correlations differ, so the community definition matters when interpreting the association. [Community denominators and coverage](results/community_summary.csv) · [Community edge statistics and Rice residences](results/community_edges.csv) · [Graph and existing-node homophily change](results/graph_homophily.csv).

![Detected communities and observed groups at Rice](results/figures/community_homophily.png)

## Reproduction and limits

The [100-split transductive reference](BASE_REFERENCE.md) tests Cora and PubMed on the same arrival cohort using raw plus spectral coordinates and a 60%-of-whole-graph training set. This regime uses additional labels and topology during preprocessing. Differences versus the arriving-node study combine those changes. At fixed raw model, labels, coefficients and fully restored adjacency, the same C&S operator gives the same predictions irrespective of the name given to the split.

All uncertainty intervals in this report concern random splits/training on each fixed graph. They do not estimate variability across independently sampled networks, annotation noise, selectively missing real-world edges, or time. Label quotas give a fair retrospective comparison while limiting operational claims about choosing annotations whose classes are still unknown. Increasing the number of splits improves precision for this benchmark without resolving those design limitations.

## What was saved and verified?

The six dataset databases and one base-reference database keep the split-level metrics and 110 representative checkpoints. Every mask can be reconstructed from its graph and seed and checked against its stored fingerprint. One trained model serves all 15 arrival protocols. The temporary raw-score queue was removed after verification. [Run and checkpoint audit](results/audit.json) · [Published-table audit](results/report_audit.json) · [Class counts](results/class_counts.csv) · [Storage](results/storage.json).

These timings cover fitting the three independent policy MLPs together for a 30% budget, including validation and producing raw predictions. CPU times use one split on two threads. GPU times are medians over 100 splits on the study’s RTX 2080 Ti hardware. A CPU can run a small experiment. The complete study benefits from GPU batching. Propagation and analysis have separate runtimes. [Evaluation timing](results/evaluation_time.json).

| Dataset | CPU seconds / 3 fits (one split) | GPU seconds / 3 fits (median) |
|---|---|---|
| Cora | 7.24 | 0.41 |
| PubMed | 25.69 | 0.68 |
| AmazonPhoto | 12.16 | 0.48 |
| RomanEmpire | 25.62 | 0.84 |
| AmazonRatings | 26.91 | 0.77 |
| Rice31 | 4.13 | 0.37 |
