"""Inspect or export one role allocation or one saved MLP checkpoint."""
import argparse
import hashlib
import io
import json
import sqlite3
import zlib
from pathlib import Path

import numpy as np

from .data import BUDGETS, DATASETS, POLICIES, build_split, load_graph, stratified_panel
from .storage import CFG, OUT, unpack


def mask_arrays(graph, args):
    split = build_split(graph, args.seed)
    if args.base:
        from .base_reference import transductive_masks
        train, validation, test = transductive_masks(graph, split, args.seed)
        return dict(train=train, validation=validation, test=test)
    return dict(old=split.old, arrival=split.arrival, existing_test=split.test,
                validation=split.validation, candidates=split.candidates,
                train=split.train[args.budget, args.policy],
                paired_arrival_panel=stratified_panel(split.arrival,graph.y,CFG["panel_size"],args.seed))


def read_checkpoint(args):
    import torch
    from correct_smooth.models import BasePredictor
    path = args.results / ("base.sqlite" if args.base else args.dataset+".sqlite")
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        if args.base:
            row=db.execute("SELECT state_pt FROM example_checkpoints WHERE dataset=? AND seed=?",
                           (args.dataset,args.seed)).fetchone()
        else:
            row=db.execute("SELECT checkpoint,metadata FROM fits WHERE seed=? AND budget=? AND policy=?",
                           (args.seed,args.budget,args.policy)).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"No stored checkpoint for this selection. Representative checkpoints use seed {CFG['first_seed']}.")
    blob=bytes(row[0]) if args.base else zlib.decompress(row[0])
    weights=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
    first=weights["layers.0.weight"]
    last=weights["layers.8.weight"]
    classifier=BasePredictor(first.shape[1],last.shape[0],hidden=first.shape[0])
    classifier.load_state_dict(weights,strict=True)
    classifier.eval()
    with torch.no_grad():
        x=torch.zeros(1,first.shape[1])
        if not torch.isfinite(classifier(x)).all():
            raise ValueError("Non-finite logits during checkpoint verification")
    metadata=dict(inputs=first.shape[1],classes=last.shape[0],hidden=first.shape[0],
                  trainable_parameters=sum(p.numel() for p in classifier.parameters()),
                  state_sha256=hashlib.sha256(blob).hexdigest())
    if not args.base:
        training=unpack(row[1])
        metadata.update(epoch=training["best_epoch"],validation_accuracy=training["validation_accuracy"])
    return blob,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what",choices=["split","checkpoint"])
    parser.add_argument("--dataset",required=True,choices=DATASETS)
    parser.add_argument("--seed",type=int,default=CFG["first_seed"])
    parser.add_argument("--budget",type=int,choices=BUDGETS)
    parser.add_argument("--policy",choices=POLICIES)
    parser.add_argument("--base",action="store_true",help="Select the spectral 60/20/20 transductive reference")
    parser.add_argument("--results",type=Path,default=OUT,help="Directory of trained databases (checkpoint operation)")
    parser.add_argument("--output",type=Path,help="Write one new .npz (split) or .pt (weights); defaults to inspection only")
    args=parser.parse_args()
    if args.base and (args.dataset not in ("Cora","PubMed") or args.budget is not None or args.policy is not None):
        parser.error("--base uses Cora/PubMed and its fixed 60%-of-all-nodes training protocol")
    if args.seed<0:
        parser.error("Seed must be nonnegative")
    if not args.base:
        args.budget=args.budget or 30
        args.policy=args.policy or "random"
    if args.output and args.output.exists():
        parser.error(f"Choose a new export path. This file already exists: {args.output}")
    result=dict(dataset=args.dataset,seed=args.seed,task="transductive" if args.base else "arrival")
    if not args.base:
        result.update(budget=args.budget,policy=args.policy)
    if args.what=="split":
        graph=load_graph(args.dataset)
        arrays=mask_arrays(graph,args)
        result["node_count"]={k:len(v) for k,v in arrays.items()}
        result["class_count"]={k:np.bincount(graph.y[v],minlength=graph.classes).tolist() for k,v in arrays.items()}
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open("xb") as f:
                np.savez_compressed(f,**arrays)
    else:
        blob,metadata=read_checkpoint(args)
        result.update(metadata)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open("xb") as f:
                f.write(blob)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
