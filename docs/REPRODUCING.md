# Reproducing the experiments

Run Python modules from the root of the cloned repository. Use Python 3.12 and the [pinned study dependencies](../requirements.txt). The [environment record](../environment.json) and [Windows package lock](../requirements-lock.txt) describe the published CUDA run. To match that software environment, install the CUDA 12.8 PyTorch wheel first.

```sh
python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt -r requirements.txt
```

## Inputs and integrity

```sh
python -m cs_arrivals.package_sources --verify
python -m cs_arrivals.prepare
```

The first command uses the Python standard library to verify the [release manifest](../reproducibility.json). It checks source, inputs and published results in a fresh checkout. The second checks the raw input hashes, processes the five PyG datasets, verifies their canonical features, labels, node ordering and adjacency, and checks the Rice31 matrix. Preparation writes derived files under `data/<dataset>/`. Subsequent runs reuse them across splits and arrival protocols. To restore a missing upstream raw file, use `python -m cs_arrivals.prepare --fetch-missing`. The exact spectral arrays are tracked in Git so the archived spectral checkpoints use their original coordinates.

## Execution

| Command | Scope and output |
|---|---|
| `python -m cs_arrivals.reproduce example --device cpu` | One Cora split, all six budgets, three policies and 15 protocols. The numerical audit is in `work/example/results/audit_partial.json`. |
| `python -m cs_arrivals.reproduce full --device cuda:0` | All six graphs and 100 seeds, the citation reference, aggregate and subgroup analyses, figures and audited results in `work/full/`. |
| `python -m correct_smooth base --config configs/base.yaml --output-dir work/ten_split` | Original ten-split Cora/PubMed reproduction with linear models, MLPs, LP, smoothing and correction ablations, including the additional-validation-label experiment. |

The first two commands accept `--workers` and `--output`. Use a results directory such as `work/alternate/results` for a separate run. Training commits completed budget groups, and evaluation commits completed splits. Repeating an interrupted run resumes those units. Compaction removes temporary probability matrices at the end of a full run. Use a fresh output directory to retrain after compaction.

For an individual split, the equivalent stages are:

```sh
python -m cs_arrivals.prepare --datasets Cora
python -m cs_arrivals.fit --datasets Cora --start 4000 --stop 4001 --device cpu --output work/example/results
python -m cs_arrivals.evaluate --datasets Cora --start 4000 --stop 4001 --workers 1 --output work/example/results
python -m cs_arrivals.crossed --datasets Cora --start 4000 --stop 4001 --workers 1 --device cpu --output work/example/results
python -m cs_arrivals.audit --datasets Cora --first 4000 --count 1 --partial --device cpu --output work/example/results
```

## Results, figures and checkpoints

Run `python -m cs_arrivals.interpretation` to regenerate the full-batch peer-edge interactions and the upper bounds on gains from degree-based label placement. It reads the archived split scores and placement table and writes [peer_edge_interaction.csv](../results/peer_edge_interaction.csv) and [placement_gain_bounds.csv](../results/placement_gain_bounds.csv) under `results/`. Use `--output` to select another completed results directory.

`python -m cs_arrivals.audit --reports-only --audit-file work/report_audit.json` independently recomputes the summary and budget comparisons from the published split results. The full training audit and the float64 propagation checks were run before compaction. Their records are [audit.json](../results/audit.json) and [crossed_numerics.json](../results/crossed_numerics.json).

Each graph database stores model metadata in `fits`, network diagnostics in `evaluated`, and all protocol scores in `crossed`. Decode compressed result rows with `cs_arrivals.storage.unpack`. In the tables, `batch_size=0` denotes all arrivals together, `retention` is the fraction of arrival-to-existing edges retained, and `peers=1` enables edges among same-batch arrivals. Accuracy in [performance.csv](../results/performance.csv) is a fraction. Columns ending in `_pp` use percentage points.

```sh
python -m cs_arrivals.export split --dataset Cora --seed 4057 --budget 20 --policy degree_coverage --output exports/cora-split.npz
python -m cs_arrivals.export checkpoint --dataset Cora --seed 4000 --budget 20 --policy degree_coverage --output exports/cora.pt
python -m cs_arrivals.export checkpoint --dataset PubMed --base --output exports/pubmed-spectral.pt
```

Run `prepare` before reconstructing a split. Each split can be regenerated from its seed. Representative checkpoints are retained for seed 4000. Exported PyTorch state dictionaries load into `correct_smooth.models.BasePredictor` with the reported input width, class count and hidden width 64.

To reproduce the tables alone, copy the published `.sqlite` files into a new directory named `results`, then run `python -m cs_arrivals.report --output <directory>` and `python -m cs_arrivals.degree_effects --output <directory>`. Run `python -m cs_arrivals.plots --output <directory>` for the figures. The [full runner](../cs_arrivals/reproduce.py) shows the remaining commands for diagnostics and reports. The separate CPU timing exercise can be repeated with `python -m cs_arrivals.timing --cpu-benchmark --output <directory>`.
