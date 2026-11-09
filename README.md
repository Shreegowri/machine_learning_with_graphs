# Correct & Smooth under node arrival and biased labels

Reproduction of **Combining Label Propagation and Simple Models Out-performs Graph Neural Networks**, followed by controlled inductive and degree-based label-selection experiments on Cora and PubMed.

Completed results: [project overview](runs/RESULTS.md), [base reproduction](runs/base/REPORT.md), [arrival study](runs/arrival/REPORT.md), [label-placement study](runs/degree/REPORT.md).

Follow-up experiments: [60% / 30% / 10% label-budget study, correction ablation, and CPU/GPU timings](runs/label_budget_study/REPORT.md).

## Run

Python 3.10+; the validated local environment is `.venv` (Python 3.12, PyTorch 2.7.1 CUDA 12.8, PyG 2.7.0). CPU execution also works. Windows PowerShell commands:

```powershell
# Fresh environment (omit when using the supplied .venv):
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[test]"

# Download once, then experiments work offline:
.\.venv\Scripts\python.exe -m correct_smooth prepare
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m correct_smooth base --smoke
.\.venv\Scripts\python.exe -m correct_smooth base

# Required numerical audit, then the extensions in order:
.\.venv\Scripts\python.exe scripts/audit_base.py
.\.venv\Scripts\python.exe -m correct_smooth arrival
.\.venv\Scripts\python.exe -m correct_smooth degree
.\.venv\Scripts\python.exe scripts/audit_extensions.py
.\.venv\Scripts\python.exe scripts/refresh_diagnostics.py
.\.venv\Scripts\python.exe scripts/summarize_results.py

# Regenerate a report from saved metrics:
.\.venv\Scripts\python.exe -m correct_smooth report --report-stage degree
```

Use `--dataset Cora`, `--seeds 0 1`, `--device cpu`, `--config PATH`, or `--output-dir PATH` to override a run. Smoke outputs are always nested under `smoke/` and must never be reported as reproduction results. Completed matching runs and model checkpoints are reused. Use a different output directory when changing experimental settings.

## Base experiment

`configs/base.yaml` specifies ten random 60/20/20 splits, **not** Planetoid's public 20-label-per-class masks. The four base predictors are raw-feature linear, raw-plus-spectral linear, raw-plus-spectral MLP, and raw-feature MLP. Spectral features use 128 leading regularized eigenvectors with the authors' SCDM rotation. No dense graph-sized matrix is constructed.

MLPs have three linear layers, 64 hidden channels, BatchNorm then ReLU then dropout 0.5 on hidden layers. Train-only batches determine BatchNorm statistics. Adam uses learning rate 0.01 and no weight decay. Training runs 300 epochs for MLPs and 1,000 for linear models. Checkpoints maximize validation accuracy, breaking ties by validation cross-entropy. Raw features are unmodified, as in the original repository's non-Arxiv path.

Every predictor is evaluated before post-processing, after correction alone (both variants), smoothing alone, and full C&S (both variants). LP is reported once per split. Each ablation is selected independently on validation accuracy; it is not a matched-hyperparameter causal decomposition. Ties select the first deterministic candidate.

- Autoscale uses symmetric normalized adjacency and propagated `one_hot(label) - probability` residuals, with the reference's finite-value and scale guards.
- FDiff uses row-normalized adjacency and restores observed training residuals at every iteration. Its alpha grid additionally includes 1.0, the paper's harmonic fixed diffusion.
- Smoothing uses symmetric normalization, training-label injection at initialization, restart to the initial scores, and clipping to [0,1] after each iteration. No self loops are added.
- Table 4 variants add validation labels **only to final smoothing**, with correction, base model, and selected settings frozen. They are explicitly separated from training-label-only results.

Propagation matches the authors' `outcome_correlation.py` and is checked numerically against PyG. Zero-error autoscale safely returns the original predictions; isolated-node scores stay finite. C&S scores are not necessarily normalized probabilities; accuracy uses argmax and no probability-calibration claims are made.

## Artifacts and interpretation

Under `runs/base/`: `summary.csv`, `paper_comparison.csv`, `results.csv`, `reproduction.png`, environment/configuration manifests, and per-dataset/per-seed splits, checkpoints, full predictions, selected validation settings, metrics, and completion records. Input file hashes and actual graph counts are recorded in `data/<dataset>/provenance.json`.

The attached PDF is **arXiv v2 (November 2020)**. Its training-label-only MLP+Autoscale reference values are 87.39% for Cora and 89.33% for PubMed. Differences above two percentage points are flagged for investigation. Original citation-network split seeds and all hyperparameters are unavailable, and the authors' released runner covers OGB rather than Cora/PubMed, so this is a method reproduction rather than bitwise recovery of their runs.

Graph counts differ between the paper and standard PyG Planetoid files: this implementation records the actual binary, symmetrized, loop-free graphs (Cora: 5,278 unique undirected edges; PubMed: 44,324). It does not silently substitute paper counts or add edges to make them match.

Summary standard deviations use sample SD across seeds. 95% intervals use the Student-t interval across paired seed-level values; `gain_over_base` is computed per seed before aggregation. These intervals describe variation under the tested splits and seeds, not independent replications of the underlying citation networks.

## Arrival and label-placement protocols

`configs/arrival.yaml` inherits the base training settings; `configs/degree.yaml` inherits the arrival settings. The CLI refuses to run extensions until both datasets have ten completed base runs and all 80 predictors have passed the numerical audit. Extensions use **raw-feature MLP + Autoscale C&S**; spectral embeddings and FDiff remain base-reproduction comparisons.

For each seed, 20% of nodes are sampled by class and removed with all incident edges. Of the remaining graph, 60% are selected as training labels, 10% are reserved for validation, 10% for existing-node testing, and 20% remain unlabeled. Integer budgets use nearest-integer counts and largest-remainder class quotas. Training nodes are sampled from the candidate pool remaining after validation and test reservation. Validation nodes remain part of the existing graph; no validation labels are propagated. All preprocessing, selection degrees, fitting, checkpoint selection, and C&S tuning precede arrival. Arrival validation is therefore existing-node validation, not a simulated-arrival tuning split.

The classifier is frozen before arrival. At inference C&S is recomputed on the available augmented graph. A batch contains every held-out arrival; a singleton episode contains one arrival and starts from the same existing graph each time (no accumulation). A fixed class-stratified sample of up to 200 arriving nodes is scored in both protocols. Full-batch results additionally include all arrivals. Singleton existing-node accuracy/macro-F1 is averaged over episodes *within each seed*, not treated as extra independent runs.

Arrival-to-existing edges are independently retained with probability 0, .25, or 1, using shared random uniforms for nested edge sets. The 25% condition is Bernoulli thinning, so its realized fraction need not be exactly 25%. Existing-to-existing edges never change. Batch arrival-to-arrival edges are independently switched fully off/on. Isolated singleton inference uses an exact disconnected-block calculation; it preserves the same predictions as running full C&S.

The label-placement experiment uses the full batch with all incident edges. It compares uniform sampling, sampling without replacement with weights `degree + 1`, and equal allocation across four within-class degree rank groups. Seeded tie-breaking and capacity-aware redistribution define small/uneven groups. All policies use identical existing/arrival/validation/test nodes, budgets, and class quotas. Selection uses only existing-graph degrees. Each policy retrains the MLP, using the same architecture/optimizer/checkpoint rule; C&S hyperparameters are selected only under the random policy and shared across policies. Labels used to construct class-controlled masks are retrospective benchmark information, not model inputs.

Evaluation degree groups use 25th/50th/75th percentile cutoffs from the existing graph, applied to the degree visible in each inference episode. Boundaries are upper-inclusive (degree <= cutoff). Equal degrees stay together; tied cutoffs can leave empty groups. Empty groups have zero counts and missing metrics. These evaluation groups differ from the within-class rank groups used for label sampling.

## Extension outputs

Each stage has `REPORT.md`, `summary.csv`, raw `results.csv`, `comparison.png`, `subgroups.png`, `correlation_summary.csv`, `homophily_summary.csv`, and status/environment/configuration files. The degree stage also reports `paired_policy_comparisons.csv` (accuracy differences against random sampling, with paired 95% intervals).

Each seed saves its observed/arriving partition, fixed evaluation/query IDs, degree cutoffs, selected parameters, label sets, predictions for every condition, per-node diagnostics, per-seed correlations, and graph statistics. Checkpoints and training curves are shared under `runs/extension_models/`; the random-policy model is identical across arrival and degree stages.

Homophily is the fraction of observed neighbors sharing the true class (undefined for isolated nodes); graph homophily is the analogous fraction of undirected edges. Reports distinguish old-old, old-new, and new-new edges and before/after levels. Spearman correlations between homophily and MLP error, C&S error, and correctness gains are computed separately for held-out cohorts and within degree groups. Full labels are available only in the diagnostic/evaluation layer. Correlations are descriptive, not causal. No community-level homophily, temporal-arrival claim, or generalization beyond the tested graphs/protocols is implied.

The base propagation audit also records validation prediction sensitivity at 200 versus 50 iterations. It does not retune the experiment or inspect test labels to choose iteration counts. `requirements-lock.txt` records the installed environment; CUDA-specific wheels require the PyTorch CUDA wheel index when recreating that lock.

## Lower label budgets and compute benchmark

The additional study varies training labels to 30% and 10% of existing nodes and retains the same arrival, validation, test, and candidate pools as the 60% study. It uses the full-batch/all-edges protocol, all three label-selection policies, and ten seeds per dataset. Class quotas are identical across policies at each budget. Training sets need not be nested across budgets. The validation-label allowance remains a separate 10% of existing nodes; it is not included in the stated training budget. All tested budgets are reported, without selecting the best budget from test results.

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_devices.py
.\.venv\Scripts\python.exe -m correct_smooth degree --config configs/degree_30pct.yaml
.\.venv\Scripts\python.exe -m correct_smooth degree --config configs/degree_10pct.yaml
.\.venv\Scripts\python.exe scripts/analyze_label_budgets.py
```

The benchmark performs three fresh 300-epoch MLP fits per dataset and device, using four CPU threads. Run it without concurrent training jobs for comparable timings. It reports training/validation-loop time separately from setup and times SciPy C&S on CPU. The analysis script checks all 180 policy runs across the three budgets, verifies fixed evaluation partitions and label quotas, and recomputes a smoothing-only ablation using the exact smoothing settings already chosen for C&S. This is a controlled removal of correction, not a separately tuned smoothing-only baseline.

The arrival study compares singletons with one batch containing every held-out arrival. Intermediate-sized batches and cumulative streaming arrival have not been evaluated.

## References

- Attached `c&s_paper_base.pdf`, Tables 2/4, Section 2, Appendix A.
- [Authors' repository](https://github.com/CUAI/CorrectAndSmooth): `outcome_correlation.py` (blob `39e8c73861b4843713ed77a29293b62d47b1a028`), `norm_spec.jl`, `gen_models.py`.
- [PyG C&S implementation](https://pytorch-geometric.readthedocs.io/en/2.7.0/_modules/torch_geometric/nn/models/correct_and_smooth.html).
- [PyG Planetoid datasets](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.datasets.Planetoid.html).

