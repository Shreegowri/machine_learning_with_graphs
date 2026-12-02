"""Reconstruct measured timings without counting one shared GPU batch three times."""
from pathlib import Path
import csv
import json
import sqlite3
import numpy as np
from .storage import CFG, OUT, unpack


def summarize(output=OUT):
    results=[]
    blocks=[]
    for ds in CFG["datasets"]:
        path=Path(output)/(ds+".sqlite")
        db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
        train={}
        for seed,budget,blob in db.execute("SELECT seed,budget,metadata FROM fits"):
            train.setdefault((seed,budget),[]).append(unpack(blob)["training_seconds"])
        for budget in CFG["budgets"]:
            times=[sum(t) for (s,b),t in train.items() if b==budget and len(t)==len(CFG["policies"])]
            results.append(dict(dataset=ds,budget=budget,trained_policy_groups=len(times),
                train_three_policies_median_seconds=float(np.median(times)),train_three_policies_p10_seconds=float(np.quantile(times,.1)),
                train_three_policies_p90_seconds=float(np.quantile(times,.9))))
        detail=[unpack(row[0])["evaluation_seconds"] for row in db.execute("SELECT result FROM evaluated")]
        cross=[unpack(row[0])["seconds"] for row in db.execute("SELECT result FROM crossed")]
        blocks.append(dict(dataset=ds,detail_splits=len(detail),crossed_splits=len(cross),detailed_eval_median_seconds=float(np.median(detail)),
                           crossed_eval_median_seconds=float(np.median(cross))))
        db.close()
    with (output/"training_time.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    (output/"evaluation_time.json").write_text(json.dumps(blocks,indent=2)+"\n")


def cpu_benchmark(output):
    """Time a three-policy fit on the real split using the CPU code path."""
    import time
    import torch
    from .data import build_split, load_graph
    from .model import clear_model_cache, fit_models

    torch.set_num_threads(2)
    rows = []
    for ds in CFG['datasets']:
        graph = load_graph(ds)
        seed, budget = CFG['first_seed'], 30
        split = build_split(graph, seed)
        masks = [split.train[budget, pol] for pol in CFG['policies']]
        start = time.perf_counter()
        fit_models(graph.x, graph.y, masks, split.validation, seed, 'cpu',
                   epochs=CFG['epochs'], hidden=CFG['hidden'], dropout=CFG['dropout'], lr=CFG['learning_rate'])
        rows.append(dict(dataset=ds, seed=seed, training_budget=budget, models=len(masks),
                         threads=torch.get_num_threads(), epochs=CFG['epochs'], elapsed_seconds=time.perf_counter()-start))
        clear_model_cache()
    (output/'cpu_timing.json').write_text(json.dumps(rows, indent=2)+'\n')


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-benchmark', action='store_true')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if args.cpu_benchmark:
        cpu_benchmark(args.output)
    else:
        summarize(args.output)
