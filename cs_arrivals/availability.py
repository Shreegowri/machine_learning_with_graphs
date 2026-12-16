"""Prospective class-blind acquisition under degree-biased annotation access.

One result blob per graph, split and budget. Pools and purchases regenerate
from their seeds. The original study databases are read only for split audits.
"""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from scipy import sparse
from scipy.stats import rankdata
import torch

from .data import build_split, DATASETS, load_graph
from .fit import ids_hash
from .model import clear_model_cache, fit_models
from .propagation import normalize
from .storage import CFG, HERE, OUT, lock_value, pack, unpack


CONTACT = {"low": -1, "neutral": 0, "high": 1}
POLICIES = ("random", "degree_weighted", "degree_coverage")
BUDGETS = (10, 30)
DEST = OUT / "availability"


def acquisitions(old, candidates, degree, cutoffs, seed, budget):
    """Create contacted pools and purchases without taking class labels as input."""
    n = len(old)
    b = (n * budget + 50) // 100
    ranks = (rankdata(degree, method="average") - 1) / max(1, n - 1)
    pos = np.searchsorted(old, candidates)
    if len(candidates) < 2 * b or not np.array_equal(old[pos], candidates):
        raise ValueError("Insufficient or invalid purchase candidates")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 731]))
    contact_key, purchase_key = rng.exponential(size=(2, len(candidates)))
    groups = np.searchsorted(cutoffs, degree[pos], side="left")
    band_order = rng.permutation(4)
    arms = []
    for contact, direction in CONTACT.items():
        intensity = np.exp(np.log(4) * direction * ranks[pos])
        pool = np.sort(np.argsort(contact_key / intensity, kind="stable")[:2*b])
        uniform = pool[np.argsort(purchase_key[pool], kind="stable")]
        weighted = pool[np.argsort(purchase_key[pool] / (degree[pos[pool]] + 1), kind="stable")]
        bands = [uniform[groups[uniform] == band] for band in band_order]
        orders = np.concatenate([np.arange(len(ids)) for ids in bands])
        coverage = np.concatenate(bands)[np.argsort(orders, kind="stable")]
        for policy, order in zip(POLICIES, (uniform, weighted, coverage), strict=True):
            bought = np.sort(order[:b])
            arms.append(dict(contact=contact, policy=policy, pool=candidates[pool],
                             train=candidates[bought], pool_rank=float(ranks[pos[pool]].mean()),
                             train_rank=float(ranks[pos[bought]].mean()),
                             train_bands=np.bincount(groups[bought], minlength=4),
                             pool_bands=np.bincount(groups[pool], minlength=4)))
    return arms


def operator(adjacency, device):
    op = normalize(adjacency)
    op.sort_indices()
    return torch.sparse_csr_tensor(torch.as_tensor(op.indptr, device=device),
                                   torch.as_tensor(op.indices, device=device),
                                   torch.as_tensor(op.data, device=device), size=op.shape)


def diffuse(op, initial, alpha, steps, low, high):
    """Batched columns follow the same clipped recurrence as the scalar reference."""
    shape = initial.shape
    state = initial.contiguous().view(shape[0], -1)
    residual = ((1 - alpha) * initial).reshape(shape[0], -1).contiguous()
    for _ in range(steps):
        state = torch.sparse.addmm(residual, op, state, alpha=alpha).clamp_(low, high)
    return state.reshape(shape)


def correction(op, p, labels, indices, alpha, steps):
    if alpha == 0:
        return p
    k = torch.arange(p.size(1), device=p.device)[:, None]
    r = torch.zeros_like(p)
    r[indices, k] = -p[indices, k]
    r[indices, k, labels] += 1
    sigma = r[indices,k].abs().sum((1, 2)) / indices.size(1)
    r = diffuse(op, r, alpha, steps, -1, 1)
    factors = sigma.view(1,-1,1) / r.abs().sum(2,keepdim=True)
    factors = torch.where((factors <= 1000) & factors.isfinite(), factors, 1)
    return p + r * factors


def smooth(op, c, labels, indices, alpha, steps):
    k = torch.arange(c.size(1), device=c.device)[:, None]
    base = c.clone()
    base[indices,k] = 0
    base[indices,k,labels] = 1
    return base.clamp_(0,1) if alpha == 0 else diffuse(op, base, alpha, steps, 0, 1)


def tune(op, probabilities, train, labels, val, val_labels, cfg):
    k = probabilities.size(1)
    counts = torch.full((k,), -1, device=probabilities.device)
    best = torch.zeros((k,2), device=probabilities.device)
    for ac in cfg["correction_grid"]:
        c = correction(op, probabilities, labels, train, ac, cfg["steps"])
        for asm in cfg["smoothing_grid"]:
            s = smooth(op, c, labels, train, asm, cfg["steps"])
            score = (s[val].argmax(2) == val_labels[:,None]).sum(0)
            improve = score > counts
            best[:,0] = torch.where(improve, ac, best[:,0])
            best[:,1] = torch.where(improve, asm, best[:,1])
            counts = torch.maximum(counts, score)
    return best.cpu().numpy().round(3), counts.cpu().numpy() / len(val)


def classify(op, p, train, labels, strengths, steps):
    pred = torch.empty(p.shape[:2], dtype=torch.long, device=p.device)
    # Only the grid cells actually selected by validation need full-graph propagation.
    for (ac, asm) in np.unique(strengths, axis=0).tolist():
        group = torch.as_tensor(np.flatnonzero((strengths == [ac, asm]).all(axis=1)), device=p.device)
        tr, y = train[group], labels[group]
        c = correction(op, p[:,group], y, tr, round(ac,2), steps)
        pred[:,group] = smooth(op, c, y, tr, round(asm,2), steps).argmax(2)
    return pred.cpu().numpy()


def scores(y, pred, classes):
    confusion = np.bincount(y*classes + pred, minlength=classes**2).reshape(classes,classes)
    hits = confusion.diagonal()
    total = confusion.sum(0) + confusion.sum(1)
    return {"accuracy": float(hits.sum()/len(y)),
            "macro_f1": float(np.divide(2*hits,total,out=np.zeros(classes),where=total>0).mean())}


def open_results(dataset, out):
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out / (dataset+".sqlite"), timeout=120)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS manifest(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS splits(seed INT,budget INT,result BLOB,PRIMARY KEY(seed,budget));
    """)
    signature = hashlib.sha256()
    for name in ("availability.py","model.py","data.py","config.json","propagation.py","../correct_smooth/propagation.py"):
        signature.update((HERE/name).read_bytes())
    lock_value(db, "implementation_sha256", signature.hexdigest())
    return db


def run_dataset(dataset, args):
    graph = load_graph(dataset)
    device = torch.device(args.device)
    full_op = operator(graph.adjacency,device)
    with closing(open_results(dataset,args.output)) as db, closing(sqlite3.connect(
            (OUT/(dataset+".sqlite")).resolve().as_uri()+"?mode=ro", uri=True)) as prior:
        lock_value(db,"graph_sha256",graph.digest)
        for seed in range(args.start,args.stop):
            done = {r[0] for r in db.execute("SELECT budget FROM splits WHERE seed=?",(seed,))}
            if set(BUDGETS) <= done:
                continue
            start = time.monotonic()
            s = build_split(graph,seed)
            hashes = {f"{name}_hash": ids_hash(getattr(s,name)) for name in ("arrival","validation","test")}
            saved = prior.execute("SELECT metadata FROM fits WHERE seed=? AND budget=10 AND policy='random'",(seed,)).fetchone()
            if not saved or any(unpack(saved[0])[key] != value for key,value in hashes.items()):
                raise ValueError(f"Split identity differs from the original for {dataset}/{seed}")
            old_graph = graph.adjacency[s.old][:,s.old]
            op = operator(old_graph,device)
            degree = np.diff(old_graph.indptr)
            val = torch.as_tensor(np.searchsorted(s.old,s.validation), device=device)
            val_y = torch.as_tensor(graph.y[s.validation], device=device)
            for budget in BUDGETS:
                if budget in done:
                    continue
                arms = acquisitions(s.old,s.candidates,degree,s.degree_cutoffs,seed,budget)
                train = np.stack([arm["train"] for arm in arms])
                labels = torch.as_tensor(graph.y[train],device=device)
                models = fit_models(graph.x,graph.y,train,s.validation,seed,device,
                                    epochs=CFG["epochs"],hidden=CFG["hidden"],dropout=CFG["dropout"],
                                    lr=CFG["learning_rate"])
                raw = np.stack([model.pop("probabilities") for model in models],axis=1)
                p = torch.as_tensor(raw,device=device)
                strengths, accuracy = tune(op,p[s.old],torch.as_tensor(np.searchsorted(s.old,train),device=device),
                                           labels,val,val_y,CFG)
                pred = classify(full_op,p,torch.as_tensor(train,device=device),labels,strengths,CFG["steps"])
                base = raw.argmax(2)
                rows = []
                for k,(arm,model) in enumerate(zip(arms,models,strict=True)):
                    pool = arm.pop("pool")
                    ids = arm.pop("train")
                    class_counts = np.bincount(graph.y[ids], minlength=graph.classes)
                    neighbors = np.asarray(graph.adjacency[s.arrival][:,ids].sum(1)).ravel()
                    row = dict(**arm, **model, pool_n=len(pool), pool_hash=ids_hash(pool), train_n=len(ids),
                               train_hash=ids_hash(ids), class_counts=class_counts,
                               missing_classes=int((class_counts==0).sum()), ac=float(strengths[k,0]),
                               asm=float(strengths[k,1]), cs_validation_accuracy=float(accuracy[k]),
                               arrival_seed_neighbor_fraction=float((neighbors>0).mean()),
                               arrival_mean_seed_neighbors=float(neighbors.mean()))
                    for role, nodes in (("arrival",s.arrival),("existing",s.test)):
                        for method,outcome in (("mlp",base),("cs",pred)):
                            for metric,value in scores(graph.y[nodes],outcome[nodes,k],graph.classes).items():
                                row[f"{role}_{method}_{metric}"] = value
                    rows.append(row)
                with db:
                    db.execute("INSERT INTO splits VALUES(?,?,?)",(seed,budget,pack(dict(**hashes, rows=rows))))
            print(f"{dataset} {seed} {time.monotonic()-start:.2f}s",flush=True)
    clear_model_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start", type=int, default=4000)
    parser.add_argument("--stop", type=int, default=4100)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    if not 4000 <= args.start < args.stop <= 4100:
        parser.error("The archived split seeds are 4000 through 4099.")
    torch.set_num_threads(1)
    for dataset in args.datasets:
        run_dataset(dataset,args)


if __name__ == "__main__":
    main()
