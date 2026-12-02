"""Rebuild every split independently of model fitting and verify class coverage."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import BUDGETS, POLICIES, DATASETS, ROOT, build_split, load_graph, stratified_panel
from .storage import OUT


def audit_dataset(name, seeds, panel_size):
    graph = load_graph(name)
    summary = defaultdict(list)
    fingerprints = []
    counts = np.bincount(graph.y)
    for seed in seeds:
        split = build_split(graph, seed)
        panel = stratified_panel(split.arrival, graph.y, panel_size, seed)
        universe = np.concatenate((split.arrival, split.validation, split.test, split.candidates))
        assert np.array_equal(np.sort(universe), np.arange(graph.n))
        assert np.array_equal(np.sort(np.concatenate((split.arrival, split.old))), np.arange(graph.n))
        assert set(panel).issubset(split.arrival) and len(set(panel)) == len(panel)
        digest = hashlib.sha256()
        for label in ("arrival", "validation", "test", "candidates", "panel"):
            ids = panel if label == "panel" else getattr(split, label)
            by_class = np.bincount(graph.y[ids], minlength=graph.classes)
            assert np.all(by_class > 0)
            summary[label, 0].append(by_class)
            digest.update(ids.astype("<i8").tobytes())
        for policy in POLICIES:
            previous = np.empty(0, dtype=int)
            for budget in BUDGETS:
                ids = split.train[budget, policy]
                assert len(ids) == (len(split.old)*budget+50)//100
                assert np.all(np.diff(ids) > 0)
                assert np.isin(ids, split.candidates).all() and np.isin(previous, ids).all()
                n_train = np.bincount(graph.y[ids], minlength=graph.classes)
                assert np.array_equal(n_train, split.quotas[budget]) and n_train.min() > 0
                if policy == "random":
                    summary["train_all_policies", budget].append(n_train)
                digest.update(ids.astype("<i8").tobytes())
                previous = ids
        fingerprints.append(digest.hexdigest())
    assert len(fingerprints) == len(set(fingerprints))
    rows = []
    for (role,budget), values in summary.items():
        val = np.array(values)
        for cls in range(graph.classes):
            rows.append(dict(dataset=name,role=role,budget=budget,class_id=cls,
                             population_count=int(counts[cls]),min=int(val[:,cls].min()),
                             mean=float(val[:,cls].mean()),max=int(val[:,cls].max())))
    result = dict(nodes=graph.n, edges=graph.adjacency.nnz//2, classes=graph.classes,
                  seeds=len(seeds), first_seed=seeds[0], last_seed=seeds[-1],
                  policy_budget_checks=len(seeds)*len(BUDGETS)*len(POLICIES),
                  masks_sha256_by_seed=dict(zip(map(str,seeds),fingerprints)))
    return result,rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--datasets",nargs="+",default=DATASETS)
    parser.add_argument("--first",type=int,default=4000)
    parser.add_argument("--count",type=int,default=100)
    config=json.loads((ROOT/"config.json").read_text(encoding="utf-8"))
    parser.add_argument("--panel-size",type=int,default=config["panel_size"])
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    seeds=list(range(args.first,args.first+args.count))
    summary,rows={},[]
    for name in args.datasets:
        result,classes=audit_dataset(name,seeds,args.panel_size)
        summary[name]=result
        rows.extend(classes)
        print(name,result["seeds"],"splits ok", flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"split_audit.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    with (args.output/"class_counts.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
