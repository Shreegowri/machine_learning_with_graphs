# Correct & Smooth for newly arriving nodes under biased label availability

How much does graph propagation help when a node arrives after training, and how does the answer change with the choice of nodes to label? This study compares a raw-feature MLP and Correct & Smooth (C&S) on Cora, PubMed, Amazon Photo, Roman Empire, Amazon Ratings and Rice31. Each dataset has 100 class-stratified splits, six training budgets from 10% to 60% of existing nodes, and three class-matched label-placement policies. The 15 arrival protocols vary batch size, links to existing nodes and links between arrivals.

With random placement, 30% training labels and all edges visible, C&S gained 15.73 accuracy points over its MLP on Cora. On Roman Empire, validation selected zero correction and smoothing on all 100 splits at that budget. Across 72 full-batch, all-edges placement comparisons, 25 favored random placement after adjustment for multiple comparisons. Neither degree-based policy had an established overall advantage under that test. [Results interpretation and proposed follow-up experiments (Word)](docs/Node%20arrival%20study%20interpretation.docx) · [Findings and figures](FINDINGS.md) · [Experimental design](DESIGN.md) · [Base-paper reproduction](BASE_REFERENCE.md)

![Arrival accuracy by dataset, training budget and label placement](results/figures/budget.png)

## Appendix G. Can degree coverage repair biased access to labels?

The [Appendix G experiment](availability_extra/) separates which nodes are available for labeling from which labels we buy. It reuses the six graphs and 100 matched splits. Run `python -m cs_arrivals.availability_rebuild` after setup to reproduce Figure 8, Table 17 and the paired tests from all 10,800 additional fits. The appendix includes separate instructions for retraining.

## Reproduce a result

Run these commands from the repository root with Python 3.12. The Windows and Linux CPU setup uses the PyTorch CPU wheel. Python package installation requires internet access or a local wheel cache. All six graph inputs and both reference spectral embeddings are included.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m cs_arrivals.package_sources --verify
python -m pytest -q
python -m cs_arrivals.reproduce example --device cpu
```

The example trains 18 MLPs on Cora split 4000, evaluates all 15 arrival protocols, and checks the results against independent calculations. Outputs are written to `work/example/results/`. To inspect the published results directly, run `python -m cs_arrivals.status` or open the [accuracy and macro-F1 table](results/performance.csv).

## Reproduce the full study

```sh
python -m cs_arrivals.reproduce full --device cuda:0
```

The full command prepares the graphs, trains 10,800 arrival-study models and 200 transductive reference models, then generates the tables, figures and audits under `work/full/`. CPU execution uses `--device cpu`. The published models used CUDA. CPU and GPU arithmetic can yield different checkpoints and predictions on close decisions. [Setup, individual stages and checkpoint exports](docs/REPRODUCING.md) · [Recorded software and hardware](environment.json)

## Repository contents

| Location | Contents |
|---|---|
| [cs_arrivals/](cs_arrivals/) | Model fitting, propagation, arrival protocols, sampling, evaluation, audits and report generation. [Study configuration](cs_arrivals/config.json). |
| [correct_smooth/](correct_smooth/) and [configs/](configs/) | Original transductive reproduction code and settings, including the spectral embedding and correction ablations. |
| [cs_arrivals/graph_support/](cs_arrivals/graph_support/) | Shared PyG adapters, graph fingerprinting, community detection and seed reachability used in the arrival experiments. |
| [data/](data/) | Original benchmark inputs and the reference spectral coordinates. [Data descriptions and attribution](DATASETS.md) · [Dataset fingerprints](dataset_manifest.json). |
| [results/](results/) | Published per-split results, 110 representative checkpoints in seven SQLite databases, aggregate tables, figures and numerical audits. |
| [references/base/](references/base/) | Ten-split citation benchmark used for the historical Tables 2 and 4 comparison. |
| [tests/](tests/) | Numerical propagation, data isolation, sampling, training and protocol tests. |

The experiments simulate arrivals on fixed graph snapshots. Class labels control the retrospective sampling quotas. The reported variation is across splits of each graph. The original C&S method is from Huang et al., *Combining Label Propagation and Simple Models Out-performs Graph Neural Networks*. [Paper](https://arxiv.org/abs/2010.13993) · [Authors’ implementation](https://github.com/CUAI/CorrectAndSmooth)
