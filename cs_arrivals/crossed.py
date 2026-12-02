"""Joint propagation for the complete split × budget × placement × protocol design.

Each matrix column still belongs to a separate model/class. Packing columns
allows one sparse matrix multiply to service many independent predictions.
Only aggregate matched/full metrics are retained in the per-graph SQLite DB.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import os
from pathlib import Path
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from correct_smooth.propagation import normalize
from .data import build_split, load_graph, stratified_panel
from .graph_eval import GraphStudy, _scores
from .storage import CFG, OUT, db_for, lock_value, pack, unpack, source_signature


class MultiModel:
    """Independent Autoscale C&S with per-fit anchors and global residual scales."""
    def __init__(self, probabilities, train_ids, train_labels, settings, device="cpu"):
        self.device = device
        self.p = np.ascontiguousarray(np.stack(probabilities,axis=1),dtype=np.float32)
        n, self.fits, self.classes = self.p.shape
        self.mlp = self.p.argmax(2)
        self.r = np.zeros_like(self.p)
        self.seed = np.full((n,self.fits),-1,dtype=np.int64)
        self.sigma = np.empty(self.fits,dtype=np.float32)
        for j,(nodes,y) in enumerate(zip(train_ids,train_labels,strict=True)):
            self.seed[nodes,j] = y
            self.r[nodes,j] = -self.p[nodes,j]
            self.r[nodes,j,y] += 1
            # Match the scalar evaluation's float32 reduction before diffusion.
            self.sigma[j] = np.abs(self.r[nodes,j]).sum()/len(nodes)
        self.settings = settings
        self.steps = settings[0]["steps"]
        if any(s["steps"]!=self.steps for s in settings):
            raise ValueError("All propagation depths must agree")
        # If alpha is zero, that fit does no sparse work for that stage.
        self.indices = {field: {a:np.flatnonzero([s[field]==a for s in settings])
                               for a in sorted({s[field] for s in settings}) if a!=0}
                        for field in ("ac","asm")}
        if device!="cpu":
            import torch
            self.torch = torch
            self.p = torch.as_tensor(self.p, device=device)
            self.r = torch.as_tensor(self.r, device=device)
            self.seed = torch.as_tensor(self.seed, device=device)
            self.sigma = torch.as_tensor(self.sigma, device=device)
            self.indices = {k:{a:torch.as_tensor(j,device=device) for a,j in v.items()} for k,v in self.indices.items()}

    def diffuse(self, op, initial, a, lo, hi):
        if self.device=="cpu":
            shape = initial.shape
            start = np.ascontiguousarray(initial.reshape(shape[0],-1))
            restart = (1-a)*start
            x = start
            for _ in range(self.steps):
                x = op @ x
                x *= a
                x += restart
                np.clip(x,lo,hi,out=x)
            return x.reshape(shape)
        torch = self.torch
        shape = initial.shape
        x = initial.reshape(shape[0],-1).contiguous()
        restart = (1-a)*x
        for _ in range(self.steps):
            x = torch.sparse.mm(op,x).mul_(a).add_(restart).clamp_(lo,hi)
        return x.reshape(shape)

    def predict(self, op, ids, targets, has_training=True):
        if self.device=="cpu":
            c = self.p[ids].copy()
            if has_training:
                for a,js in self.indices["ac"].items():
                    if not len(js):
                        continue
                    initial = self.r[np.ix_(ids,js)]
                    rr = self.diffuse(op,initial,a,-1.,1.)
                    mag = np.abs(rr).sum(2)
                    scale = np.ones_like(mag)
                    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
                        np.divide(self.sigma[js],mag,out=scale,where=mag>0)
                    scale[(~np.isfinite(scale)) | (scale>1000)] = 1
                    c[:,js] += rr * scale[:,:,None]
                seeds = self.seed[ids]
                nodes,js = np.nonzero(seeds>=0)
                c[nodes,js] = 0
                c[nodes,js,seeds[nodes,js]] = 1
            final = np.clip(c[targets],0,1)
            for a,js in self.indices["asm"].items():
                final[:,js] = self.diffuse(op,c[:,js],a,0.,1.)[targets]
            return final.argmax(2)
        torch = self.torch
        dev = self.device
        operator = torch.sparse_csr_tensor(torch.as_tensor(op.indptr,device=dev),
            torch.as_tensor(op.indices,device=dev),torch.as_tensor(op.data,device=dev),size=op.shape,device=dev)
        ids = torch.as_tensor(ids,device=dev)
        targets = torch.as_tensor(targets,device=dev)
        c = self.p.index_select(0,ids)
        if has_training:
            residual = self.r.index_select(0,ids)
            for a,js in self.indices["ac"].items():
                rr = self.diffuse(operator,residual.index_select(1,js),a,-1.,1.)
                mag = rr.abs().sum(2)
                scale = self.sigma[js]/mag
                scale = torch.where(scale.isfinite() & (scale<=1000),scale,1.)
                c[:,js] += rr * scale[:,:,None]
            seeds = self.seed.index_select(0,ids)
            nodes,js = torch.where(seeds>=0)
            c[nodes,js] = 0
            c[nodes,js,seeds[nodes,js]] = 1
        final = c.index_select(0,targets).clamp_(0,1)
        for a,js in self.indices["asm"].items():
            z = self.diffuse(operator,c.index_select(1,js),a,0.,1.)
            final[:,js] = z.index_select(0,targets)
        return final.argmax(2).cpu().numpy()


def crossed_evaluation(study, y, models, fit_keys):
    out = []
    def record(size,r,peers,cohort,indices,cs):
        mlp = models.mlp[indices]
        labels = y[indices]
        for j,(budget,policy) in enumerate(fit_keys):
            for method,pred in (("mlp",mlp[:,j]),("cs",cs[:,j])):
                out.append(dict(budget=budget,policy=policy,batch_size=size,retention=r,peers=int(peers),
                                cohort=cohort,method=method,**_scores(labels,pred,models.classes)))
    old_test = models.predict(study.old_op,study.old,study.test)
    for r in (0.,.25,1.):
        for size in (0,16,1):
            full = size==0
            batches = [study.all_new] if full else [study.query[x:x+size] for x in range(0,len(study.query),size)]
            for peers in ((False,) if size==1 else (False,True)):
                panel = []
                for batch in batches:
                    e = study._episode(batch,r,peers,full)
                    new_ids = study.arrival[batch]
                    if not e.links.nnz:
                        old = old_test
                        cs = models.predict(normalize(e.peers),new_ids,np.arange(len(batch)),False) if e.peers.nnz else models.mlp[new_ids]
                    else:
                        ids = np.concatenate([study.old[e.old],new_ids])
                        q = len(e.old) + np.arange(len(batch))
                        sel = np.concatenate([study.test,q]) if full else q
                        pred = models.predict(e.operator,ids,sel)
                        cs = pred[-len(q):]
                        old = pred[:len(study.test)] if full else None
                    if full:
                        record(size,r,peers,"existing_test",study.old[study.test],old)
                        record(size,r,peers,"arriving_all",new_ids,cs)
                        panel.append(cs[study.query])
                    else:
                        panel.append(cs)
                record(size,r,peers,"arriving_matched",study.arrival[study.query],np.concatenate(panel))
    return out


def check_overlaps(rows, ref):
    keys = ("budget","policy","batch_size","retention","peers","cohort","method")
    lookup = {tuple(r[k] for k in keys):r for r in rows}
    if len(lookup) != len(rows):
        raise AssertionError("Duplicate crossed scores")
    count = 0
    for r in ref:
        rr = lookup[tuple(r[k] for k in keys)]
        if rr["n"] != r["n"] or abs(rr["accuracy"]-r["accuracy"]) > 1e-12 or abs(rr["macro_f1"]-r["macro_f1"])>1e-12:
            raise ValueError(f"Crossed aggregation differs on {tuple(r[k] for k in keys)}: {rr} vs {r}")
        count += 1
    return count


_GRAPH = {}


def run_seed(ds,seed,output,device):
    t = time.monotonic()
    db = db_for(ds,output)
    db.execute("CREATE TABLE IF NOT EXISTS crossed(seed INT PRIMARY KEY,result BLOB)")
    lock_value(db,"crossed_signature",source_signature(["crossed.py","graph_eval.py","propagation.py","config.json","data.py"]))
    if db.execute("SELECT 1 FROM crossed WHERE seed=?",(seed,)).fetchone():
        db.close()
        return ds,seed,0
    row = db.execute("SELECT result FROM evaluated WHERE seed=?",(seed,)).fetchone()
    if row is None:
        raise ValueError("Waiting for settings selected on existing validation nodes")
    references = unpack(row[0])
    if ds not in _GRAPH:
        _GRAPH[ds] = load_graph(ds)
    graph = _GRAPH[ds]
    part = build_split(graph,seed)
    panel = stratified_panel(part.arrival,graph.y,CFG["panel_size"],seed)
    if not np.array_equal(panel,references["panel_ids"]):
        raise AssertionError("Cohort differs from primary analysis")
    study = GraphStudy(graph.adjacency,part.old,part.arrival,np.searchsorted(part.old,part.test),
        np.searchsorted(part.arrival,panel),seed)
    settings = {r["budget"]:r for r in references["settings"]}
    keys = [(b,p) for b in CFG["budgets"] for p in CFG["policies"]]
    values = []
    for b,p in keys:
        entry = db.execute("SELECT probs FROM pending WHERE seed=? AND budget=? AND policy=?",(seed,b,p)).fetchone()
        if entry is None:
            raise ValueError(f"Missing model probabilities {ds} {seed} {b} {p}")
        values.append(np.frombuffer(entry[0],dtype="<f4").reshape(graph.n,graph.classes))
    train = [part.train[key] for key in keys]
    def evaluate(which):
        models = MultiModel(values,train,[graph.y[t] for t in train],[settings[b] for b,p in keys],which)
        rows = crossed_evaluation(study,graph.y,models,keys)
        overlaps = check_overlaps(rows,references["scores"])
        return rows,overlaps
    used = device
    try:
        rows,overlaps = evaluate(used)
    except ValueError:
        if used=="cpu":
            raise
        # CPU reference arithmetic can resolve an accelerator floating-point tie.
        used = "cpu"
        rows,overlaps = evaluate(used)
    elapsed = time.monotonic()-t
    result = dict(scores=rows,overlap_verified=overlaps,seconds=elapsed,device=used)
    with db:
        db.execute("INSERT OR IGNORE INTO crossed VALUES(?,?)",(seed,pack(result)))
    db.close()
    return ds,seed,round(elapsed,1)


def run(args):
    datasets = args.datasets or CFG["datasets"]
    seen,live = set(),{}
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            ready = []
            for ds in datasets:
                if not (args.output/f"{ds}.sqlite").exists():
                    continue
                db = db_for(ds,args.output)
                db.execute("CREATE TABLE IF NOT EXISTS crossed(seed INT PRIMARY KEY,result BLOB)")
                seen.update((ds,s) for s, in db.execute("SELECT seed FROM crossed WHERE seed>=? AND seed<?",(args.start,args.stop)))
                ready.extend((ds,s) for s, in db.execute("SELECT seed FROM evaluated WHERE seed>=? AND seed<?",(args.start,args.stop))
                             if (ds,s) not in seen and (ds,s) not in live.values())
                db.close()
            for job in sorted(ready,key=lambda j:(j[1],j[0]))[:args.workers-len(live)]:
                live[pool.submit(run_seed,*job,args.output,args.device)] = job
            if live:
                done,_=wait(live,timeout=5,return_when=FIRST_COMPLETED)
                for f in done:
                    seen.add(live.pop(f))
                    print("crossed",*f.result(),flush=True)
            elif len(seen)>=(args.stop-args.start)*len(datasets) or args.ready_only:
                break
            else:
                time.sleep(3)


if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--datasets",nargs="+",choices=CFG["datasets"])
    ap.add_argument("--start",type=int,default=CFG["first_seed"])
    ap.add_argument("--stop",type=int,default=CFG["first_seed"]+CFG["splits"])
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--output",type=Path,default=OUT)
    ap.add_argument("--ready-only",action="store_true")
    run(ap.parse_args())
