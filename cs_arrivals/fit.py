"""Fit independent, class-matched models once per split/policy/budget."""
import argparse
import hashlib
import io
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from .data import build_split, load_graph
from .storage import CFG, OUT, db_for, lock_value, pack, source_signature


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def run(args):
    from .model import fit_models, clear_model_cache
    torch.set_num_threads(2)
    datasets = args.datasets or CFG["datasets"]
    fit_signature = source_signature(["data.py","model.py","config.json","fit.py"])
    start = CFG["first_seed"]
    stop = start + CFG["splits"]
    seeds = [s for s in range(max(start,args.start),min(stop,args.stop)) if (s-start)%args.parts == args.part]
    for offset in range(0,len(seeds),args.block):
        for ds in datasets:
            db = db_for(ds,args.output)
            lock_value(db,"fit_signature",fit_signature)
            graph = None
            for seed in seeds[offset:offset+args.block]:
                complete = {row[0] for row in db.execute("SELECT budget FROM fits WHERE seed=? GROUP BY budget HAVING count(*)=3",(seed,))}
                if len(complete)==len(CFG["budgets"]):
                    continue
                if graph is None:
                    graph = load_graph(ds)
                    lock_value(db,"graph_sha256",graph.digest)
                split = build_split(graph, seed)
                began = time.monotonic()
                for budget in CFG["budgets"]:
                    if budget in complete:
                        continue
                    masks = [split.train[budget,policy] for policy in CFG["policies"]]
                    fits = fit_models(graph.x,graph.y,masks,split.validation,seed,args.device,
                                      epochs=CFG["epochs"],hidden=CFG["hidden"],dropout=CFG["dropout"],
                                      lr=CFG["learning_rate"],return_state=seed==start)
                    records,queue = [],[]
                    for policy,mask,fit in zip(CFG["policies"],masks,fits,strict=True):
                        probs = fit.pop("probabilities")
                        state = fit.pop("state",None)
                        checkpoint = None
                        if state is not None:
                            stream=io.BytesIO()
                            torch.save(state,stream)
                            checkpoint=zlib.compress(stream.getvalue(),1)
                        fit.update(train_hash=ids_hash(mask),train_n=len(mask),class_counts=np.bincount(graph.y[mask],minlength=graph.classes),
                                   arrival_hash=ids_hash(split.arrival),validation_hash=ids_hash(split.validation),test_hash=ids_hash(split.test),
                                   device=str(args.device))
                        records.append((seed,budget,policy,pack(fit),checkpoint))
                        queue.append((seed,budget,policy,np.ascontiguousarray(probs,dtype="<f4").tobytes()))
                    with db:
                        db.executemany("INSERT INTO fits VALUES(?,?,?,?,?)",records)
                        db.executemany("INSERT INTO pending VALUES(?,?,?,?)",queue)
                print(f"trained {ds} {seed} ({time.monotonic()-began:.1f}s)",flush=True)
            clear_model_cache()
            db.close()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--datasets",nargs="+",choices=CFG["datasets"])
    parser.add_argument("--start",type=int,default=CFG["first_seed"])
    parser.add_argument("--stop",type=int,default=CFG["first_seed"]+CFG["splits"])
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=1)
    parser.add_argument("--block",type=int,default=10)
    parser.add_argument("--output",type=Path,default=OUT)
    run(parser.parse_args())


if __name__=="__main__":
    main()
