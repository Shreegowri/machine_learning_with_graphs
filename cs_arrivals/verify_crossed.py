"""Independent double-precision reference for selected episodes from six real fits.

Builds the graph from global IDs and canonical edges, computes both diffusion
recurrences directly in float64, and checks every sampled target's prediction
against the packed CUDA/CPU implementation. Only a small audit JSON is saved.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .crossed import MultiModel
from .data import build_split, load_graph
from .graph_eval import GraphStudy
from .storage import CFG,OUT,db_for,unpack


def reference(adjacency,p,train,ytrain,settings):
    a = adjacency.astype(np.float64).tocsr()
    d=np.asarray(a.sum(axis=1)).ravel()
    inv=np.divide(1.,np.sqrt(d),out=np.zeros_like(d),where=d>0)
    s=sparse.diags(inv) @ a @ sparse.diags(inv)
    base=np.asarray(p,dtype=np.float64).copy()
    truth=np.eye(base.shape[1])[ytrain]
    residual=np.zeros_like(base)
    residual[train]=truth-base[train]
    def diffuse(z,alpha,limits):
        result=z
        for _ in range(settings["steps"]):
            result=np.clip((1-alpha)*z+alpha*(s@result),*limits)
        return result
    if settings["ac"]:
        v=diffuse(residual,settings["ac"],(-1,1))
        mass=np.abs(v).sum(1)
        scale=np.divide(np.abs(residual[train]).sum()/len(train),mass,out=np.ones_like(mass),where=mass>0)
        scale[(scale>1000)|(~np.isfinite(scale))]=1
        base+=v*scale[:,None]
    base[train]=truth
    out=diffuse(base,settings["asm"],(0,1))
    if not np.isfinite(out).all():
        raise ValueError("Reference produced a nonfinite score")
    return out


def dataset_audit(name,seed,dir,device):
    graph=load_graph(name)
    split=build_split(graph,seed)
    db=db_for(name,dir)
    res=unpack(db.execute("SELECT result FROM evaluated WHERE seed=?",(seed,)).fetchone()[0])
    budget=30
    policy="random"
    p=np.frombuffer(db.execute("SELECT probs FROM pending WHERE seed=? AND budget=? AND policy=?",
        (seed,budget,policy)).fetchone()[0],dtype="<f4").reshape(graph.n,graph.classes)
    db.close()
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=2e-5):
        raise ValueError("Invalid MLP probability matrix")
    # Audit observed and prespecified nonzero settings: some real winners use no C&S.
    actual=next(r for r in res["settings"] if r["budget"]==budget)
    nonzero=dict(ac=.9,asm=.5,steps=CFG["steps"])
    train=split.train[budget,policy]
    model=MultiModel([p,p],[train,train],[graph.y[train],graph.y[train]],
                     [actual,nonzero],device=device)
    target=np.searchsorted(split.arrival,np.array(res["panel_ids"],dtype=int))
    s=GraphStudy(graph.adjacency,split.old,split.arrival,np.searchsorted(split.old,split.test),target,seed)
    ref_cross=graph.adjacency[split.arrival][:,split.old].tocsr()
    ref_cross.sort_indices()
    keep=np.random.default_rng(seed+890017).random(ref_cross.nnz)
    train_local=np.searchsorted(split.old,train)
    report=[]
    for size,r,peers in [(1,.25,False),(16,1.,True),(0,.25,True),(0,0.,True)]:
        batch=target[:size] if size else np.arange(len(split.arrival))
        new_ids=split.arrival[batch]
        observed=np.r_[split.old,new_ids]
        cross=ref_cross.copy()
        cross.data[keep>=r]=0
        cross.eliminate_zeros()
        cross=cross[batch]
        internal=graph.adjacency[new_ids][:,new_ids] if peers else sparse.csr_matrix((len(new_ids),len(new_ids)))
        a=sparse.bmat([[graph.adjacency[split.old][:,split.old],cross.T],[cross,internal]],format="csr")
        episode=s._episode(batch,r,peers,size==0)
        if episode.links.nnz:
            gids=np.r_[split.old[episode.old],new_ids]
            got=model.predict(episode.operator,gids,len(episode.old)+np.arange(len(batch)))
        else:
            from correct_smooth.propagation import normalize
            got=model.predict(normalize(episode.peers),new_ids,np.arange(len(batch)),False)
        for index,settings in enumerate([actual,nonzero]):
            truth=reference(a,p[observed],train_local,graph.y[train],settings)[-len(batch):]
            order=np.sort(truth,axis=1)
            margins=order[:,-1]-order[:,-2]
            errors=truth.argmax(1)!=got[:,index]
            if (errors & (margins>1e-5)).any():
                raise AssertionError(f"Float64 reference disagreement {name} {size} {r}")
            report.append(dict(batch=size,retention=r,peers=peers,setting=["selected","fixed_nonzero"][index],
                n=len(batch),disagreements=int(errors.sum()),disagreements_margin_gt_1e5th=int((errors&(margins>1e-5)).sum())))
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--seed",type=int,default=CFG["first_seed"])
    ap.add_argument("--output",type=Path,default=OUT)
    args=ap.parse_args()
    out={ds:dataset_audit(ds,args.seed,args.output,args.device) for ds in CFG["datasets"]}
    report=dict(seed=args.seed,device=args.device,observations=sum(r["n"] for d in out.values() for r in d),
                disagreements=sum(r["disagreements"] for d in out.values() for r in d),
                reference="float64 full episode graph; no truncation of existing components",
                by_dataset=out)
    (args.output/"crossed_numerics.json").write_text(json.dumps(report,indent=2))
    print(report["observations"],report["disagreements"])
