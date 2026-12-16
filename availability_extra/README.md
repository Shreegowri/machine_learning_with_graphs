# Appendix G. Can degree coverage repair biased access to labels?

We first sample a pool of nodes whose labels are available. We then choose which labels to buy from that pool. This separates bias in access from bias in selection. The main study matches class counts. Here neither step uses candidate labels.

[Figure 8](../results/figures/label_availability.png) · [Table 17](availability_table_17.csv) · [Findings](findings.json) · [All 10,800 fits](availability_splits.csv.gz)

## Reproduce the published analysis

Follow the [Python setup](../README.md#reproduce-a-result) and run all commands from the repository root. The archived analysis needs no model training or dataset download.

```sh
python -m cs_arrivals.package_sources --verify
python -m pytest -q tests/test_availability.py
python -m cs_arrivals.availability_rebuild
```

The last command recomputes and checks the four tables and regenerates the figure and findings in `work/availability_rebuilt/`. The numeric checks are independent of the PNG byte comparison. Fonts and plotting libraries can change the rendering.

To check the saved selections against the original six graphs and the main study's split records, run

```sh
python -m cs_arrivals.prepare
python -m cs_arrivals.availability_rebuild --check-masks
```

This reconstructs the arrival, validation and existing-test cohorts, the contact pools, the purchased labels and the class proportions. The [raw graph inputs](../DATASETS.md) and the original split databases in [results](../results/) are already in the repository.

## Refit the models

Run `python -m cs_arrivals.prepare` before the first fit. A small CPU run fits 18 models on Cora for seed 4000.

```sh
python -m cs_arrivals.availability --datasets Cora --start 4000 --stop 4001 --device cpu --output work/availability_smoke
```

For the full experiment use a separate output directory. Use `--device cuda` with a CUDA build of PyTorch and a compatible GPU. Device arithmetic may change checkpoint selection. A run resumes completed split and budget pairs in the same directory.

```sh
python -m cs_arrivals.availability --device cpu --output work/availability_refit
python -m cs_arrivals.availability_export --output work/availability_refit
python -m cs_arrivals.availability_rebuild --input work/availability_refit/availability_splits.csv.gz
```

The export checks the six new databases, regenerates the purchases and records the split table and audit. The final command analyzes the new fits in `work/availability_refit_analysis/` without requiring them to match the published estimates. The [archived audit](availability_audit.json) also includes a repeat of Cora seeds 4000 and 4001. To repeat that check on the same device as the full run, use a fresh repeat directory.

```sh
python -m cs_arrivals.availability --datasets Cora --start 4000 --stop 4002 --device cpu --output work/availability_repeat
python -m cs_arrivals.availability_export --output work/availability_refit --repeat work/availability_repeat
```

## Design and interpretation

The [sampling and training code](../cs_arrivals/availability.py) reuses seeds 4000 through 4099 for each graph. At each budget B (10% or 30% of existing nodes), sample 2B eligible candidates without replacement. Contact weights are 4⁻ʳ, 1 or 4ʳ for low-degree, neutral or high-degree access, where r is normalized degree rank on the existing graph with ties averaged. Within a shared pool, buy B labels uniformly, with weights proportional to degree plus one, or by rotating across occupied degree bands. Tune each model on existing validation nodes and score all arrivals together with all edges.

The [export](../cs_arrivals/availability_export.py) stores one row per graph, seed, budget, contact rule and purchase rule. The [analysis](../cs_arrivals/availability_analysis.py) pairs outcomes by seed within each graph. The [rebuild script](../cs_arrivals/availability_rebuild.py) generates the report table and the Roman Empire comparison.

| File | What it measures |
| --- | --- |
| [Summary](availability_summary.csv) | Accuracy, macro-F1 and label access for 108 combinations, each over 100 splits. |
| [Repair tests](availability_repair.csv) | Cost is neutral minus biased accuracy under uniform purchase. Benefit is coverage minus uniform accuracy in the biased pool. Interaction is that benefit minus the benefit in the neutral pool. Effects are in percentage points. |
| [Purchase comparisons](availability_purchases.csv) | Each degree policy versus uniform purchase in the same pool. Positive differences favor the degree policy. The MLP change and the change in the C&S increment sum to the total change. |
| [Split records](availability_splits.csv.gz) | Accuracy and F1 as fractions, selected parameters, selection hashes, training class counts and class proportions summarized by total variation. Total variation is half the sum of absolute differences in class shares relative to all eligible candidates. |

Figure 8 shows ordinary paired 95% t intervals. A repair requires positive cost, benefit and interaction. We take the largest of the three one-sided paired p-values and apply Holm adjustment across 24 cases. None passed at 5%. Separate two-sided Holm adjustments cover 24 access comparisons and 72 purchase comparisons. Of the 72, 16 favored uniform purchase, none favored a degree policy and 56 were inconclusive. These results concern the tested contact rules and arrival protocol.
