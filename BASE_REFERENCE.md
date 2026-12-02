# Transductive Cora and PubMed reference

In the new stratified reference each seed uses its full arrival cohort as the test set. All topology is visible when computing the original 128 spectral coordinates and during C&S, as required in a transductive reproduction. The MLP receives raw features concatenated with the spectral coordinates. Training uses 60% of **all** nodes. The final arrival study's 60% budget uses 60% of **existing** nodes (approximately 48% of all nodes). Their feature sets, graph visibility and labeled budgets therefore differ. The shared target identities enable paired evaluation but do not isolate the cost of withholding edges.

The final reference uses 300 epochs, two 64-wide hidden layers, BatchNorm, ReLU, dropout 0.5 and Adam 0.01. The selected epoch maximizes validation accuracy, breaking ties by validation cross-entropy. Validation selects the correction and smoothing strengths jointly over the original six-by-six Autoscale grid. Each stage runs 50 iterations. Only training labels propagate in the new 100-seed runs. The original ten-seed reproduction is preserved, including its separate Table 4 variant.

| Dataset | Original paper Table 2 | Original reproduction, 10 splits | Final stratified reference, 100 splits | Paired C&S gain over same MLP, percentage points [95% interval] |
|---|---:|---:|---:|---:|
| Cora | 87.39% | 88.21 ± 1.08 | 88.02 ± 1.37 | +11.68 [+11.35, +12.01] |
| PubMed | 89.33% | 89.70 ± 0.56 | 89.28 ± 0.44 | +0.77 [+0.70, +0.83] |

SD reflects seed-to-seed variation in test accuracy on this graph. The paired Student-t intervals refer to Monte Carlo variation across the assigned splits and training randomization, conditional on the observed graph. The percentages reported for the paper refer to the supplied arXiv v2 tables.

[Original reproduction and ablations](references/base/REPORT.md) · [Full comparison including Table 4 access](results/base_summary.csv) · [Per-seed results and representative model checkpoints](results/base.sqlite)
