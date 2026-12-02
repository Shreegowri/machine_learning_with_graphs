"""Dense transductive reference on the same 100 held-out arrival cohorts."""
import argparse
import hashlib
import io
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from correct_smooth.propagation import tune_postprocessing
from correct_smooth.utils import fingerprint
from .data import ROOT, _allocation, _rng, _rounded, build_split, load_graph
from .model import clear_model_cache, fit_models
from .storage import OUT


ALPHAS = [.1, .5, .8, .9, .95, .99]


def transductive_masks(graph, split, seed):
    """Match the arrival test cohort; include the 60%-existing random training arm."""
    previous = split.train[60, "random"]
    counts = np.bincount(graph.y[split.old], minlength=graph.classes)
    eligible = np.bincount(graph.y[split.candidates], minlength=graph.classes)
    quota = _allocation(counts,_rounded(graph.n,60),split.quotas[60],eligible,_rng(seed,51))
    remaining = np.setdiff1d(split.candidates,previous,assume_unique=True)
    by_class = [previous]
    for cls in range(graph.classes):
        ids = remaining[graph.y[remaining] == cls]
        by_class.append(_rng(seed,52,cls).choice(ids,size=quota[cls]-split.quotas[60][cls],replace=False))
    train = np.sort(np.concatenate(by_class))
    validation = np.setdiff1d(split.old,train,assume_unique=True)
    assert np.min(np.bincount(graph.y[validation],minlength=graph.classes))>0
    return train, validation, split.arrival


def _spectral_features(graph):
    a = graph.adjacency
    key = fingerprint(a.indptr,a.indices,a.data,128,"regularized_scdm_v1")[:16]
    path=ROOT.parent/"data"/graph.name/f"spectral_{key}.npy"
    embedding=np.load(path,allow_pickle=False)
    if embedding.shape != (graph.n,128):
        raise ValueError(f"Unexpected spectral embedding shape at {path}")
    return np.concatenate([graph.x,embedding],axis=1),hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--datasets",nargs="+",default=["Cora","PubMed"],choices=["Cora","PubMed"])
    parser.add_argument("--first",type=int,default=4000)
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output",type=Path,default=OUT/"base.sqlite")
    args=parser.parse_args()
    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    database=sqlite3.connect(args.output,timeout=60)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("CREATE TABLE IF NOT EXISTS runs (dataset TEXT, seed INTEGER, metadata TEXT, PRIMARY KEY(dataset,seed))")
    database.execute("CREATE TABLE IF NOT EXISTS example_checkpoints (dataset TEXT PRIMARY KEY, seed INTEGER, state_pt BLOB)")
    settings=dict(model="MLP raw + 128 regularized spectral", hidden=64,layers=3,dropout=.5,lr=.01,
                  epochs=300, weight_decay=0, correction="autoscale",alphas=ALPHAS,iterations=50,
                  validation_in_propagation=False,split="60/20/20, all classes; test = arrival; train contains random 60%-existing arm",
                  checkpoint="maximize validation accuracy; tie-break minimum validation cross-entropy",
                  graph="binary undirected, all nodes and all edges throughout")
    for name in args.datasets:
        rows_done={r[0] for r in database.execute("SELECT seed FROM runs WHERE dataset=?",(name,))}
        jobs=[seed for seed in range(args.first,args.first+args.count) if seed not in rows_done]
        if not jobs:
            continue
        graph=load_graph(name)
        x,embedding_hash=_spectral_features(graph)
        for seed in jobs:
            started=time.perf_counter()
            split=build_split(graph,seed)
            train,validation,test=transductive_masks(graph,split,seed)
            keep_example=not database.execute("SELECT 1 FROM example_checkpoints WHERE dataset=?",(name,)).fetchone()
            model=fit_models(x,graph.y,[train],validation,seed,args.device,return_state=keep_example)[0]
            z=model["probabilities"]
            best=tune_postprocessing(z,graph.adjacency,train,graph.y[train],validation,graph.y[validation],
                                     ALPHAS, [1.], 50, methods=("autoscale",))["cs_autoscale"]
            result=dict(settings=settings, device=args.device,embedding_sha256=embedding_hash,
                        train_n=len(train),validation_n=len(validation),test_n=len(test),
                        counts={k:np.bincount(graph.y[v]).tolist() for k,v in (("train",train),("validation",validation),("test",test))},
                        masks_sha256=hashlib.sha256(np.concatenate((train,validation,test)).astype("<i8").tobytes()).hexdigest(),
                        best_epoch=model["best_epoch"],mlp_validation=model["validation_accuracy"],
                        cs_validation=best["validation_accuracy"], selected=best["parameters"])
            # The model, checkpoint and C&S selection above see no test labels.
            for key,pred in (("mlp",z),("cs",best["scores"])):
                top=pred[test].argmax(axis=1)
                result[key+"_accuracy"]=float(np.mean(top==graph.y[test]))
                result[key+"_macro_f1"]=float(f1_score(graph.y[test],top,average="macro"))
            result["runtime_seconds"]=time.perf_counter()-started
            with database:
                database.execute("INSERT INTO runs VALUES(?,?,?)",(name,seed,json.dumps(result)))
                if keep_example:
                    buffer=io.BytesIO(); torch.save(model["state"],buffer)
                    database.execute("INSERT INTO example_checkpoints VALUES(?,?,?)",(name,seed,buffer.getvalue()))
            if seed == jobs[0] or (seed+1)%10==0:
                print(f"{name} seed {seed} complete, {result['runtime_seconds']:.2f}s",flush=True)
        clear_model_cache()
    database.close()


if __name__=="__main__":
    main()
