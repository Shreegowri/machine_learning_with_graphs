"""Tune on existing validation nodes, then score all specified arrival conditions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import os
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
from .data import build_split, load_graph, stratified_panel
from .propagation import frozen, normalize, select
from .storage import CFG, OUT, db_for, lock_value, pack, source_signature


_graphs = {}


def evaluate_one(ds,seed,output):
    from .graph_eval import GraphStudy
    db = db_for(ds,output)
    signature = source_signature(["evaluate.py","graph_eval.py","propagation.py","config.json"])
    lock_value(db,"evaluation_signature",signature)
    if db.execute("SELECT 1 FROM evaluated WHERE seed=?",(seed,)).fetchone():
        db.close()
        return ds,seed,0
    if ds not in _graphs:
        _graphs[ds]=load_graph(ds)
    graph=_graphs[ds]
    s=build_split(graph,seed)
    val=np.searchsorted(s.old,s.validation)
    test=np.searchsorted(s.old,s.test)
    panel=stratified_panel(s.arrival,graph.y,CFG["panel_size"],seed)
    q=np.searchsorted(s.arrival,panel)
    before=time.monotonic()
    study=GraphStudy(graph.adjacency,s.old,s.arrival,test,q,seed,
                     native_communities=getattr(graph,"observed_community",None))
    operator=normalize(graph.adjacency[s.old][:,s.old])
    result={"settings":[], "panel_ids":panel.tolist()}
    for budget in CFG["budgets"]:
        settings=None
        for policy in CFG["policies"]:
            row=db.execute("SELECT probs FROM pending WHERE seed=? AND budget=? AND policy=?",(seed,budget,policy)).fetchone()
            if row is None:
                raise RuntimeError(f"Missing trained model {ds}/{seed}/{budget}/{policy}")
            p=np.frombuffer(row[0],dtype="<f4").reshape(graph.n,graph.classes)
            train=s.train[budget,policy]
            train_local=np.searchsorted(s.old,train)
            if policy=="random":
                settings=select(operator,p[s.old],train_local,graph.y[train],val,graph.y[s.validation],CFG)
                result["settings"].append(dict(budget=budget,**settings))
            observations=study.evaluate(graph.y,p,train_local,frozen(settings),budget=budget,policy=policy,
                                        steps=CFG["steps"],protocol_policy="random",protocol_budget=30,accept_sigma=True)
            for group,records in observations.items():
                result.setdefault(group,[]).extend(dict(budget=budget,policy=policy,**{k:v for k,v in rec.items() if k not in ("budget","policy")}) for rec in records)
    elapsed=time.monotonic()-before
    result["evaluation_seconds"]=elapsed
    with db:
        db.execute("INSERT INTO evaluated VALUES(?,?)",(seed,pack(result)))
        # Joint protocol evaluation also needs these scores. Finalization clears the queue.
    db.close()
    return ds,seed,round(elapsed,1)


def run(args):
    datasets=args.datasets or CFG["datasets"]
    total=(args.stop-args.start)*len(datasets)
    seen=set()
    live={}
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            available=[]
            for ds in datasets:
                if not (Path(args.output)/f"{ds}.sqlite").exists():
                    continue
                db=db_for(ds,args.output)
                seen.update((ds,seed) for seed, in db.execute("SELECT seed FROM evaluated WHERE seed>=? AND seed<?",(args.start,args.stop)))
                ready=db.execute("SELECT seed FROM pending WHERE seed>=? AND seed<? GROUP BY seed HAVING count(*)=? ORDER BY seed",
                                 (args.start,args.stop,len(CFG["budgets"])*len(CFG["policies"])))
                available.extend((ds,seed) for seed, in ready if (ds,seed) not in seen and (ds,seed) not in live.values())
                db.close()
            for job in sorted(available,key=lambda x:(x[1],x[0]))[:max(0,args.workers-len(live))]:
                live[pool.submit(evaluate_one,*job,args.output)]=job
            if live:
                done,_=wait(live,timeout=5,return_when=FIRST_COMPLETED)
                for f in done:
                    job=live.pop(f)
                    print("evaluated",*f.result(),flush=True)
                    seen.add(job)
            elif len(seen)>=total or args.ready_only:
                break
            else:
                time.sleep(3)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--datasets",nargs="+",choices=CFG["datasets"])
    p.add_argument("--start",type=int,default=CFG["first_seed"])
    p.add_argument("--stop",type=int,default=CFG["first_seed"]+CFG["splits"])
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--ready-only",action="store_true")
    run(p.parse_args())
