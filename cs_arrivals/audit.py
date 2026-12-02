"""Independent numerical and stored-result checks for the final arrival study.

Databases are opened read-only; fitting, propagation selection and result writers
are never invoked against stored runs. A tiny synthetic MLP exercise tests that
changing held-out data cannot affect a checkpoint on fixed masks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sqlite3
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr, t, ttest_1samp
from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F

from .data import build_split, load_graph, stratified_panel
from .storage import CFG, OUT, source_signature


def digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def read_blob(value):
    return json.loads(zlib.decompress(value))


def database(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)


class Checks:
    def __init__(self):
        self.counts = Counter()

    def test(self, family, condition, detail=""):
        if not condition:
            raise AssertionError(f"{family} failed: {detail}")
        self.counts[family] += 1


def independently_propagate(adj, probs, train, labels, ac, asm, steps):
    """Straightforward float64 normalized-adjacency reference (no production helpers)."""
    adjacency = sparse.csr_matrix(adj, dtype=float)
    d = np.asarray(adjacency.sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1 / np.sqrt(d[d > 0])
    op = sparse.diags(inv) @ adjacency @ sparse.diags(inv)
    p = np.asarray(probs, dtype=float)
    yy = np.eye(p.shape[1])[labels]
    errors = np.zeros_like(p)
    errors[train] = yy - p[train]
    residual = errors.copy()
    if ac > 0 and len(train):
        average_error = np.abs(errors).sum() / len(train)
        for _ in range(steps):
            residual = np.clip(ac * (op @ residual) + (1 - ac) * errors, -1, 1)
        norm = np.abs(residual).sum(1)
        scale = np.divide(average_error, norm, out=np.ones_like(norm), where=norm > 0)
        scale[(~np.isfinite(scale)) | (scale > 1000)] = 1
        p = p + residual * scale[:, None]
    init = p.copy()
    init[train] = yy
    result = init.copy()
    for _ in range(steps):
        result = np.clip(asm * (op @ result) + (1 - asm) * init, 0, 1)
    return result


def numerical_controls(check, device):
    from correct_smooth.data import Graph
    from correct_smooth.propagation import normalize
    from .model import fit_models, clear_model_cache
    from .propagation import frozen

    rng = np.random.default_rng(2244)
    n = 100
    graph_array = np.triu((rng.random((n,n)) < .06).astype(np.float32), 1)
    graph_array += graph_array.T.copy()
    graph_array[-3:, :] = 0
    graph_array[:, -3:] = 0
    graph = sparse.csr_matrix(graph_array)
    p = rng.dirichlet(np.ones(3), size=n).astype(np.float32)
    y = np.arange(n) % 3
    nodes = np.arange(25)
    for ac in (0, .5, .9):
        for asm in (0, .5, .9):
            for step in (1, 5, 50):
                expect = independently_propagate(graph,p,nodes,y[nodes],ac,asm,step)
                got = frozen(dict(ac=ac,asm=asm,steps=step))(normalize(graph),p,nodes,y[nodes])["cs"]
                check.test("reference_diffusion", np.allclose(expect,got,rtol=3e-5,atol=3e-6))
                check.test("isolated_top_class", np.array_equal(got[-3:].argmax(1),p[-3:].argmax(1)))
    exact = p.copy()
    exact[nodes] = np.eye(3)[y[nodes]]
    s1 = frozen(dict(ac=.9,asm=.9,steps=50))(normalize(graph),exact,nodes,y[nodes])["cs"]
    s2 = frozen(dict(ac=0,asm=.9,steps=50))(normalize(graph),exact,nodes,y[nodes])["cs"]
    check.test("zero_residual", np.array_equal(s1,s2))

    x = rng.normal(size=(n,15)).astype(np.float32)
    g = Graph(x,y,graph,np.arange(n),"audit")
    spl = build_split(g,4041)
    isolation = np.ones(n, dtype=float)
    isolation[spl.arrival] = 0
    reduced = sparse.diags(isolation) @ graph @ sparse.diags(isolation)
    altered = Graph(x * (1 + 2 * (isolation==0)[:,None]),y,reduced,np.arange(n),"counterfactual")
    spl2 = build_split(altered,4041)
    check.test("omitted_edges_masks", (g.adjacency[spl.old][:,spl.old] !=
                                       altered.adjacency[spl2.old][:,spl2.old]).nnz == 0)
    for key, ids in spl.train.items():
        check.test("omitted_edges_masks", np.array_equal(ids,spl2.train[key]))
    # Class-controlled split creation legitimately consumes labels. Once constructed,
    # fixed masks, training data, and validation data alone may determine the fit.
    mask = spl.train[30,"random"]
    val = spl.validation
    hidden = np.setdiff1d(np.arange(n),np.r_[mask,val])
    xx, yy = x.copy(), y.copy()
    xx[hidden] *= -11
    yy[hidden] = -99
    args = dict(epochs=12, hidden=16, return_state=True)
    first = fit_models(x,y,[mask,mask],val,4041,device,**args)
    later = fit_models(xx,yy,[mask,mask],val,4041,device,**args)
    for a,b in [(first[0],first[1]),(first[0],later[0])]:
        check.test("mlp_information", a["best_epoch"] == b["best_epoch"])
        check.test("mlp_information", a["validation_accuracy"] == b["validation_accuracy"])
        check.test("mlp_information", np.array_equal(a["probabilities"][val],b["probabilities"][val]))
        for k in a["state"]:
            check.test("mlp_information", torch.equal(a["state"][k],b["state"][k]))
    clear_model_cache()


@torch.inference_mode()
def checkpoint_probabilities(states, x, device, train_device):
    """Independent grouped forward from ordinary Linear and BatchNorm state dicts."""
    target = torch.device(device)
    half = str(train_device).startswith("cuda")
    dtype = torch.float16 if half else torch.float32
    if half and target.type != "cuda":
        # Some CPU builds cannot run half precision BN with float32 statistics.
        target = torch.device("cpu")
    models = len(states)
    nclass = len(states[0]["layers.8.bias"])
    def get(key):
        return torch.stack([s[key] for s in states]).to(target)
    result = []
    for start in range(0,len(x),8192):
        values = torch.as_tensor(x[start:start+8192],device=target,dtype=dtype)
        values = F.pad(values,(0,(-values.shape[-1])%8)).expand(models,-1,-1)
        for layer in [0,4,8]:
            weights = get(f"layers.{layer}.weight").transpose(1,2)
            bias = get(f"layers.{layer}.bias")
            if layer == 0:
                weights = F.pad(weights,(0,0,0,values.shape[-1]-weights.shape[1]))
            if layer == 8:
                weights = F.pad(weights,(0,(-nclass)%8))
                bias = F.pad(bias,(0,(-nclass)%8))
            values = torch.bmm(values,weights.contiguous().to(dtype)) + bias[:,None,:].to(dtype)
            if layer != 8:
                batch, nodes, width = values.shape
                features = values.transpose(1,2).reshape(1,batch*width,nodes).contiguous()
                features = F.batch_norm(features,
                     get(f"layers.{layer+1}.running_mean").flatten(),
                     get(f"layers.{layer+1}.running_var").flatten(),
                     get(f"layers.{layer+1}.weight").flatten(),
                     get(f"layers.{layer+1}.bias").flatten(), training=False)
                values = features.reshape(batch,width,nodes).transpose(1,2).contiguous().relu()
        result.append(values[:,:,:nclass].float().softmax(-1).cpu().numpy())
    return np.concatenate(result,axis=1)


def mask_checks(check, metadata, budget, policy, split, graph):
    ids = split.train[budget,policy]
    for recorded, reference in [("train_hash",ids),("test_hash",split.test),
                                ("validation_hash",split.validation),("arrival_hash",split.arrival)]:
        check.test("recorded_mask_fingerprint", metadata[recorded] == digest(reference), recorded)
    counts = np.bincount(graph.y[ids],minlength=graph.classes)
    check.test("equal_class_quota", np.array_equal(counts,metadata["class_counts"]) and
               np.array_equal(counts,split.quotas[budget]) and counts.min()>0)
    check.test("fit_metadata", metadata["train_n"] == len(ids) and
               1 <= metadata["best_epoch"] <= CFG["epochs"] and
               0 <= metadata["validation_accuracy"] <= 1)
    h = CFG["hidden"]
    count = (graph.x.shape[1]+1)*h+(h+1)*h+(h+1)*graph.classes+4*h
    check.test("learned_parameter_count", metadata["parameters"] == count)


def representative_models(check, db, ds, seed, split, graph, device):
    probabilities = {}
    validation_worst = 0
    discrepancies = []
    for budget in CFG["budgets"]:
        rows = {p:(read_blob(meta),chk) for p,meta,chk in db.execute(
            "SELECT policy,metadata,checkpoint FROM fits WHERE seed=? AND budget=?",(seed,budget))}
        order = CFG["policies"]
        states = []
        for policy in order:
            checkpoint = rows[policy][1]
            check.test("representative_checkpoint", checkpoint is not None, (ds,budget,policy))
            states.append(torch.load(io.BytesIO(zlib.decompress(checkpoint)),
                                     map_location="cpu", weights_only=True))
        restored = checkpoint_probabilities(states,graph.x,device,rows[order[0]][0]["device"])
        for p,probs in zip(order,restored,strict=True):
            expected = rows[p][0]
            val_count = int(np.sum(probs[split.validation].argmax(1) == graph.y[split.validation]))
            saved = round(expected["validation_accuracy"] * len(split.validation))
            difference = abs(val_count-saved)
            validation_worst = max(validation_worst, difference)
            if difference:
                discrepancies.append([budget,p,"validation_count",difference])
            probabilities[budget,p] = probs
            check.test("restored_output", probs.shape == (graph.n,graph.classes) and
                       np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-6))
    return probabilities,validation_worst,discrepancies


def result_key(row):
    return (row["budget"],row["policy"],row["batch_size"],float(row["retention"]),
            bool(row["peers"]),row["cohort"])


def arrival_protocols():
    return {(size,f,peers) for size in (0,16,1) for f in (0.,.25,1.)
            for peers in ([False] if size == 1 else [False,True])}


def expected_scores():
    expected=set()
    for b in CFG["budgets"]:
        for p in CFG["policies"]:
            focal = b == CFG["protocol_budget"] and p == CFG["protocol_policy"]
            configs = {(0,1.,True),(0,0.,False)}
            if p == "random":
                configs.add((0,.25,True))
            if focal:
                configs = arrival_protocols()
            for size,f,peers in configs:
                cohorts = ["existing_test","arriving_all"] if size == 0 else []
                if focal:
                    cohorts.append("arriving_matched")
                for cohort in cohorts:
                    expected.add((b,p,size,f,peers,cohort))
    return expected


def metric_identities(check, result, split, graph):
    groups = defaultdict(list)
    metrics = defaultdict(dict)
    correlations = defaultdict(dict)
    for row in result["scores"]:
        key = result_key(row)
        check.test("unique_scores", row["method"] not in metrics[key])
        metrics[key][row["method"]] = row
    for row in result["groups"]:
        groups[result_key(row)].append(row)
    for row in result["correlations"]:
        correlations[result_key(row)][row["group"]] = row
    check.test("complete_core_protocols", set(metrics)==expected_scores())
    panel_n = len(result["panel_ids"])
    sizes = {"arriving_all":len(split.arrival),"existing_test":len(split.test),
             "arriving_matched":panel_n}
    outcome = {}
    for key,methods in metrics.items():
        b,p,size,f,peer,cohort = key
        n = sizes[cohort]
        check.test("pairs", set(methods)=={"mlp","cs"})
        for method,row in methods.items():
            check.test("n_accuracy_macro_f1",
                       row["n"]==n and 0<=row["accuracy"]<=1 and 0<=row["macro_f1"]<=1
                       and abs(row["accuracy"]*n-round(row["accuracy"]*n))<1e-7)
        base = methods["mlp"]
        a = outcome.setdefault((b,p,cohort),(base["accuracy"],base["macro_f1"]))
        check.test("mlp_protocol_invariance", a==(base["accuracy"],base["macro_f1"]))
        if cohort != "existing_test" and f==0 and not peer:
            check.test("isolated_mlp_cs_same", methods["cs"]["accuracy"]==base["accuracy"]
                       and methods["cs"]["macro_f1"]==base["macro_f1"])
        gr = {row["group"]:row for row in groups[key]}
        for row in gr.values():
            check.test("subgroup_counts", 0<=row["cs_correct"]<=row["n"]<=n and
                       0<=row["mlp_correct"]<=row["n"])
        chains = [["degree_q1","degree_q2","degree_q3","degree_q4"],
                  ["seed_path","no_seed_path"],["labeled_neighbor","no_labeled_neighbor"],
                  ["cross_0","cross_1_2","cross_3plus"],["h_low","h_mid","h_high","isolated"]]
        for chain in chains:
            check.test("subgroup_partitions", sum(gr[g]["n"] for g in chain)==n and all(
                       sum(gr[g][m+"_correct"] for g in chain)==round(methods[m]["accuracy"]*n)
                       for m in methods))
        cor = correlations[key]
        check.test("rho_support",cor["all"]["n"] == n-gr["isolated"]["n"]
                   and cor["all"]["n"] == sum(cor[g]["n"] for g in chains[0]))
        for row in cor.values():
            for col in ("rho_h_error","rho_h_mlp_error","rho_h_gain"):
                value = row[col]
                check.test("rho_range", value is None or (row["n"]>=3 and -1.00000001<=value<=1.00000001))
    community_lookup=defaultdict(list)
    for row in result["communities"]:
        community_lookup[(result_key(row),row["definition"])].append(row)
        check.test("community_counts", 0<=row["cs_correct"]<=row["n"] and
                   0<=row["mlp_correct"]<=row["n"] and
                   all(0<=row[s]<=row[k] for k,s in
                       (("internal_edges","internal_same"),("boundary_edges","boundary_same"),
                        ("old_internal_edges","old_internal_same"),("incident_endpoints","incident_same"))))
    for row in result["community_summary"]:
        key=result_key(row)
        reported=community_lookup[key,row["definition"]]
        check.test("community_cohort_partition",row["eligible_nodes"]+row["small_nodes"]+
                   row["unknown_nodes"]==sizes[key[-1]] and
                   sum(r["n"] for r in reported)==row["eligible_nodes"] and
                   len(reported)==row["eligible"])
    return metrics


def structural_blocks(check, result, graph, split, seed):
    panel = np.searchsorted(split.arrival,np.asarray(result["panel_ids"]))
    old = graph.adjacency[split.old][:,split.old].tocoo()
    old_edges = old.nnz//2
    yo,yn = graph.y[split.old],graph.y[split.arrival]
    old_agree = np.count_nonzero(yo[old.row]==yo[old.col])//2
    crossing = graph.adjacency[split.arrival][:,split.old].tocsr()
    crossing.sort_indices()
    keep = np.random.default_rng(seed+890017).random(crossing.nnz)<.25
    quarter = crossing.copy()
    quarter.data *= keep
    quarter.eliminate_zeros()
    links = {0.:sparse.csr_matrix(crossing.shape),.25:quarter,1.:crossing}
    peers = graph.adjacency[split.arrival][:,split.arrival].tocsr()
    keys=set()
    for row in result["structure"]:
        size,f,use = row["batch_size"],float(row["retention"]),bool(row["peers"])
        key=(size,f,use)
        check.test("unique_episodes", key not in keys)
        keys.add(key)
        episodes = [np.arange(len(yn))] if size==0 else [
            panel[start:start+size] for start in range(0,len(panel),size)]
        cross_n,peer_n,agree_cross,agree_peer,isolates = 0,0,0,0,0
        h_after = []
        for ids in episodes:
            e = links[f][ids].tocoo()
            a_cross = np.count_nonzero(yn[ids[e.row]]==yo[e.col])
            peer = peers[ids][:,ids].tocoo() if use else sparse.coo_matrix((len(ids),len(ids)))
            a_peer = np.count_nonzero(yn[ids[peer.row]]==yn[ids[peer.col]])//2
            deg = np.bincount(e.row,minlength=len(ids))+np.bincount(peer.row,minlength=len(ids))
            h_after.append((old_agree+a_cross+a_peer)/(old_edges+e.nnz+peer.nnz//2))
            cross_n += e.nnz
            peer_n += peer.nnz//2
            agree_cross += a_cross
            agree_peer += a_peer
            isolates += np.count_nonzero(deg==0)
        check.test("edge_block_counts", (row["old_edges"],row["cross_edges"],row["peer_edges"])==
                   (old_edges,cross_n,peer_n))
        check.test("isolates_count", row["isolates"]==isolates)
        for field,num,den in [("old_h",old_agree,old_edges),("cross_h",agree_cross,cross_n),
                              ("peer_h",agree_peer,peer_n)]:
            value = row[field]
            check.test("edge_homophily", value is None if den==0 else abs(value-num/den)<1e-12)
        check.test("graph_homophily", abs(row["graph_h_after"]-np.mean(h_after))<1e-12 and
                   abs(row["graph_h_change"]-(np.mean(h_after)-old_agree/old_edges))<1e-12)
    check.test("structure_grid", keys==arrival_protocols())


def representative_metrics(check, scores, settings, outputs, split, graph, result):
    retried_metrics = []
    group_rows={(result_key(row),row["group"]):row for row in result["groups"]}
    rho_rows={(result_key(row),row["group"]):row for row in result["correlations"]}
    y=graph.y
    a=graph.adjacency.tocsr()
    ai,aj=a.nonzero()
    degree=np.diff(a.indptr)
    same=np.bincount(ai,weights=y[ai]==y[aj],minlength=graph.n)
    local_h=np.divide(same,degree,out=np.full(graph.n,np.nan),where=degree>0)
    bands=np.searchsorted(np.quantile(np.diff(a[split.old][:,split.old].indptr),[.25,.5,.75]),degree,side="left")+1
    _,components=connected_components(a,directed=False)
    is_old=np.zeros(graph.n,bool)
    is_old[split.old]=True
    cross_count=np.bincount(ai,weights=is_old[ai]!=is_old[aj],minlength=graph.n)
    for (b,p),probs in outputs.items():
        params=settings[b]
        train=split.train[b,p]
        pred = independently_propagate(graph.adjacency,probs,train,graph.y[train],
                                       params["ac"],params["asm"],params["steps"]).argmax(1)
        for cohort,ids in [("existing_test",split.test),("arriving_all",split.arrival)]:
            key=b,p,0,1.,True,cohort
            saved = scores[key]
            y_true=graph.y[ids]
            mlp_right=probs[ids].argmax(1)==y_true
            cs_right=pred[ids]==y_true
            h=local_h[ids]
            for method,predicted in [("mlp",probs.argmax(1)),("cs",pred)]:
                test_y = graph.y[ids]
                actual_n = np.count_nonzero(predicted[ids]==test_y)
                expected = saved[method]
                expected_n = round(expected["accuracy"]*len(ids))
                recalc_f1 = f1_score(test_y,predicted[ids],labels=np.arange(graph.classes),average="macro",zero_division=0)
                if actual_n != expected_n or abs(recalc_f1-expected["macro_f1"])>1e-12:
                    retried_metrics.append([b,p,cohort,method,int(actual_n-expected_n),
                                            float(recalc_f1-expected["macro_f1"])])
                check.test("replicated_full_scores", abs(actual_n-expected_n)<=1 and
                           abs(recalc_f1-expected["macro_f1"])<.005, retried_metrics[-1:])
            coverage_masks={"isolated":degree[ids]==0,"h_low":h<.25,
                            "h_mid":(h>=.25)&(h<.75),"h_high":h>=.75}
            reach=np.isin(components[ids],components[train])
            neighbor=np.asarray(a[ids][:,train].sum(1)).ravel()>0
            cross=cross_count[ids]
            coverage_masks.update(seed_path=reach,no_seed_path=~reach,labeled_neighbor=neighbor,
                                  no_labeled_neighbor=~neighbor,cross_0=cross==0,
                                  cross_1_2=(cross>=1)&(cross<=2),cross_3plus=cross>=3)
            degree_masks={f"degree_q{g}":bands[ids]==g for g in range(1,5)}
            for name,use in {**coverage_masks,**degree_masks}.items():
                row=group_rows[key,name]
                check.test("recomputed_degree_h_groups",
                           row["n"]==int(use.sum()) and row["cs_correct"]==int(cs_right[use].sum())
                           and row["mlp_correct"]==int(mlp_right[use].sum()),(graph.name,b,p,cohort,name))
            for name,use in {"all":np.ones(len(ids),bool),**degree_masks}.items():
                use=use & np.isfinite(h)
                row=rho_rows[key,name]
                for field,indicator in [("rho_h_error",~cs_right),("rho_h_mlp_error",~mlp_right),
                                        ("rho_h_gain",cs_right.astype(int)-mlp_right.astype(int))]:
                    z=indicator[use].astype(float)
                    if len(z)<3 or np.ptp(z)==0 or np.ptp(h[use])==0:
                        check.test("recomputed_node_h_correlation",row[field] is None)
                    else:
                        coef=spearmanr(h[use],z).statistic
                        check.test("recomputed_node_h_correlation",abs(row[field]-coef)<1e-12)
            if b==CFG["protocol_budget"] and p=="random" and hasattr(graph,"observed_community"):
                membership=graph.observed_community
                ii,jj=sparse.triu(a,k=1).nonzero()
                old_vertices=np.zeros(graph.n,bool)
                old_vertices[split.old]=True
                for row in result["communities"]:
                    if result_key(row)!=key or row["definition"]!="observed":
                        continue
                    c=membership==row["community"]
                    inner=c[ii]&c[jj]
                    prev=inner&old_vertices[ii]&old_vertices[jj]
                    same_label=y[ii]==y[jj]
                    boundary=c[ii]^c[jj]
                    on_c=c[ids]
                    for field,v in [("n",on_c.sum()),("cs_correct",cs_right[on_c].sum()),
                            ("mlp_correct",mlp_right[on_c].sum()),("internal_edges",inner.sum()),
                            ("old_internal_edges",prev.sum()),("old_internal_same",(prev&same_label).sum()),
                            ("internal_same",(inner&same_label).sum()),("boundary_edges",boundary.sum()),
                            ("boundary_same",(boundary&same_label).sum())]:
                        check.test("observed_community_reconstruction",int(v)==row[field])
        if p=="random":
            valpred = independently_propagate(graph.adjacency[split.old][:,split.old],probs[split.old],
                                      np.searchsorted(split.old,train),graph.y[train],params["ac"],
                                      params["asm"],params["steps"])
            valcount=np.count_nonzero(valpred[np.searchsorted(split.old,split.validation)].argmax(1)==graph.y[split.validation])
            difference=int(valcount-round(params["validation_accuracy"]*len(split.validation)))
            check.test("validation_refit",abs(difference)<=1)
            if difference:
                retried_metrics.append([b,p,"validation","cs",difference,None])
    return retried_metrics


def crossed_metrics(check, crossed, primary, split, panel_n):
    """Audit every budget, policy and protocol, not just matched focal rows."""
    seen={}
    mlp_cache={}
    for row in crossed["scores"]:
        key=result_key(row)
        method=row["method"]
        check.test("cross_unique", (*key,method) not in seen)
        seen[*key,method]=row
        budget,policy,size,f,peers,cohort=key
        n={"existing_test":len(split.test),"arriving_all":len(split.arrival),"arriving_matched":panel_n}[cohort]
        check.test("cross_metrics",row["n"]==n and 0<=row["accuracy"]<=1 and
                   0<=row["macro_f1"]<=1 and abs(n*row["accuracy"]-round(n*row["accuracy"]))<1e-7)
        if method=="mlp":
            pair=row["accuracy"],row["macro_f1"]
            check.test("cross_fixed_predictor",mlp_cache.setdefault((budget,policy,cohort),pair)==pair)
    universe=set()
    for budget in CFG["budgets"]:
        for policy in CFG["policies"]:
            for size,f,peers in arrival_protocols():
                cohorts=["arriving_matched"] if size else ["arriving_matched","arriving_all","existing_test"]
                for cohort in cohorts:
                    key=budget,policy,size,f,peers,cohort
                    for method in ("cs","mlp"):
                        universe.add((*key,method))
                    if cohort!="existing_test" and f==0 and not peers:
                        a,b=seen[*key,"cs"],seen[*key,"mlp"]
                        check.test("cross_isolated",a["accuracy"]==b["accuracy"] and a["macro_f1"]==b["macro_f1"])
    check.test("cross_complete",set(seen)==universe)
    overlap=0
    for key,methods in primary.items():
        for m,ref in methods.items():
            other=seen[*key,m]
            check.test("cross_recomputed_overlap",all(ref[f]==other[f] for f in ("n","accuracy","macro_f1")))
            overlap+=1
    check.test("cross_overlap_counter",overlap==crossed["overlap_verified"])
    return len(seen),overlap


def transductive_audit(check,args):
    from .base_reference import _spectral_features,transductive_masks
    if not (args.output/"base.sqlite").exists() and args.partial:
        return {}
    db=database(args.output/"base.sqlite")
    outputs={}
    for name in sorted(set(args.datasets)&{"Cora","PubMed"}):
        graph=load_graph(name)
        x,hsh=_spectral_features(graph)
        row=db.execute("SELECT seed,state_pt FROM example_checkpoints WHERE dataset=?",(name,)).fetchone()
        model_id=None
        if row is not None:
            model_id,buffer=row
            state=torch.load(io.BytesIO(buffer),map_location="cpu",weights_only=True)
        else:
            check.test("base_example",args.partial)
        seeds=range(args.first,args.first+args.count)
        count=0
        gaps=[]
        for seed in seeds:
            row=db.execute("SELECT metadata FROM runs WHERE dataset=? AND seed=?",(name,seed)).fetchone()
            if row is None and args.partial:
                continue
            check.test("base_seed_complete",row is not None,(name,seed))
            r=json.loads(row[0])
            split=build_split(graph,seed)
            train,val,test=transductive_masks(graph,split,seed)
            check.test("base_masks",r["masks_sha256"]==digest(np.r_[train,val,test]) and
                       np.array_equal(test,split.arrival) and
                       np.array_equal(np.sort(np.r_[train,val,test]),np.arange(graph.n)) and
                       np.isin(split.train[60,"random"],train).all())
            check.test("base_embedding",r["embedding_sha256"]==hsh)
            for field,nodes in [("train",train),("validation",val),("test",test)]:
                cc=np.bincount(graph.y[nodes],minlength=graph.classes)
                check.test("base_class_coverage",np.array_equal(cc,r["counts"][field]) and cc.min()>0)
            if seed==model_id:
                probs=checkpoint_probabilities([state],x,args.device,r["device"])[0]
                par=r["selected"]
                corrected=independently_propagate(graph.adjacency,probs,train,graph.y[train],
                       par["correction_alpha"],par["smoothing_alpha"],par["steps"])
                for method,values in [("mlp",probs),("cs",corrected)]:
                    for field,nodes in [("validation",val),("accuracy",test)]:
                        diff=int(np.sum(values[nodes].argmax(1)==graph.y[nodes])-round(r[method+"_"+field]*len(nodes)))
                        if diff:
                            gaps.append((method,field,diff))
                        check.test("base_example_replicated",abs(diff)<=1,(name,field,diff))
                    macro=f1_score(graph.y[test],values[test].argmax(1),labels=np.arange(graph.classes),average="macro")
                    check.test("base_example_f1",abs(macro-r[method+"_macro_f1"])<.005)
                    if abs(macro-r[method+"_macro_f1"])>1e-12:
                        gaps.append((method,"macro_f1",macro-r[method+"_macro_f1"]))
            count+=1
        outputs[name]={"seeds":count,"numeric_recomputation_differences":gaps}
    db.close()
    return outputs


# Each pair records the study source digest before and after relocating the data
# paths and imports. The training and evaluation writers still require exact matches.
_RELOCATED_SOURCES = {
    "fit_signature": (
        "121671c11c9512d3f7d301a91c7bcb4ec79d4161954d8b0b3f2a80df1828c6b3",
        "c9cc5327a7708268bfae963ac05044d79c1badb150fd73577dfd7184665e24ae",
    ),
    "evaluation_signature": (
        "91827762bc75528c7120a8a96d98600b4aa47d4256b81e932867b3e836bc20f7",
        "a3141983534478851de3da4aacf61c823aea676f8ed3f2f95b8bff08a394a99d",
    ),
    "crossed_signature": (
        "23c247db93c8a5d5659de6796dddb28269596a5b9b1c28459873b582e4546ff2",
        "30d0b8f7a02a821d44c6f73a7785a4d975fa2f81d20e9eb2ed3ce11ea448e90f",
    ),
}


def check_source_signatures(path, manifest, current, partial, check):
    archived = all((manifest.get(key), current[key]) == pair
                   for key, pair in _RELOCATED_SOURCES.items())
    if archived:
        release = json.loads((OUT.parent / "reproducibility.json").read_text(encoding="utf-8"))
        expected = release["results"][f"results/{path.name}"]["sha256"]
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        check.test("archived_database_identity", checksum == expected, path.name)
    for key, digest in current.items():
        if not partial or key in manifest:
            check.test("source_signature", manifest.get(key) == digest or archived, (path.stem, key))


def audit_dataset(ds, seeds, args, check):
    path = args.output / f"{ds}.sqlite"
    db = database(path)
    graph = load_graph(ds)
    manifest = dict(db.execute("SELECT key,value FROM manifest"))
    check.test("dataset_identity",manifest["graph_sha256"]==graph.digest)
    signature_sources = {
        "fit_signature":["data.py","model.py","config.json","fit.py"],
        "evaluation_signature":["evaluate.py","graph_eval.py","propagation.py","config.json"],
        "crossed_signature":["crossed.py","graph_eval.py","propagation.py","config.json","data.py"],
    }
    current = {key: source_signature(files) for key, files in signature_sources.items()}
    check_source_signatures(path, manifest, current, args.partial, check)
    fit_count=0
    completed=0
    crossed_rows=overlap_rows=0
    cross_complete=0
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    differences=[]
    validation_worst=0
    for seed in seeds:
        rows = db.execute("SELECT budget,policy,metadata,checkpoint IS NOT NULL FROM fits WHERE seed=?",(seed,)).fetchall()
        stored = db.execute("SELECT result FROM evaluated WHERE seed=?",(seed,)).fetchone()
        crossed = db.execute("SELECT result FROM crossed WHERE seed=?",(seed,)).fetchone() if "crossed" in tables else None
        if args.partial and (len(rows)!=18 or not stored):
            continue
        split=build_split(graph,seed)
        check.test("fit_grid", {(b,p) for b,p,_,_ in rows}=={(b,p) for b in CFG["budgets"] for p in CFG["policies"]},(ds,seed))
        for budget,policy,meta,retained in rows:
            mask_checks(check,read_blob(meta),budget,policy,split,graph)
            check.test("checkpoint_policy", bool(retained) == (seed==CFG["first_seed"]))
        fit_count+=len(rows)
        check.test("seed_complete",stored is not None,(ds,seed))
        result=read_blob(stored[0])
        panel=stratified_panel(split.arrival,graph.y,CFG["panel_size"],seed)
        check.test("panel_fingerprint",np.array_equal(result["panel_ids"],panel) and
                   np.unique(graph.y[panel]).size==graph.classes)
        settings={r["budget"]:r for r in result["settings"]}
        check.test("tuning_grid",set(settings)==set(CFG["budgets"]) and
                   all(r["ac"] in CFG["correction_grid"] and r["asm"] in CFG["smoothing_grid"] and
                       r["steps"]==CFG["steps"] for r in settings.values()))
        scores=metric_identities(check,result,split,graph)
        if crossed is not None:
            n,o=crossed_metrics(check,read_blob(crossed[0]),scores,split,len(panel))
            crossed_rows+=n
            overlap_rows+=o
            cross_complete+=1
        else:
            check.test("crossed_seed_complete",args.partial,(ds,seed))
        structural_blocks(check,result,graph,split,seed)
        if seed == CFG["first_seed"]:
            probs,validation_worst,discrepancies=representative_models(check,db,ds,seed,split,graph,args.device)
            differences.extend(discrepancies)
            check.test("saved_validation_checkpoints", validation_worst<=1,(ds,discrepancies))
            differences.extend(representative_metrics(check,scores,settings,probs,split,graph,result))
        completed+=1
    if not args.partial and len(seeds)==CFG["splits"]:
        check.test("database_rows", db.execute("SELECT count(*) FROM fits").fetchone()[0]==fit_count and
                   db.execute("SELECT count(*) FROM evaluated").fetchone()[0]==completed)
        check.test("database_integrity",db.execute("PRAGMA quick_check").fetchone()[0]=="ok")
    db.close()
    return dict(fits=fit_count,seeds=completed,checkpoint_validation_max_difference_nodes=validation_worst,
                crossed_seeds=cross_complete,crossed_metric_rows=crossed_rows,rows_matched_to_core=overlap_rows,
                data_sha256=graph.digest,source_sha256={name:manifest.get(name) for name in signature_sources},
                numeric_recomputation_differences=differences)


def check_reports(output):
    """Recompute headline contrasts directly from paired per-split data."""
    checks=Checks()
    expected=defaultdict(list)
    seeds=list(range(CFG["first_seed"],CFG["first_seed"]+CFG["splits"]))
    for ds in CFG["datasets"]:
        db=database(output/f"{ds}.sqlite")
        for seed in seeds:
            row=db.execute("SELECT result FROM evaluated WHERE seed=?",(seed,)).fetchone()
            for m in read_blob(row[0])["scores"]:
                if (m["cohort"],m["retention"],m["peers"],m["batch_size"])==("arriving_all",1,1,0):
                    expected[ds,m["budget"],m["policy"],m["method"]].append((m["accuracy"],m["macro_f1"]))
        db.close()
    vals={key:np.asarray(rows) for key,rows in expected.items()}
    def read(name):
        with (output/f"{name}.csv").open(encoding="utf8",newline="") as stream:
            return list(csv.DictReader(stream))
    def close(family,observed,reference):
        checks.test(family,np.isclose(float(observed),reference,rtol=1e-7,atol=1e-11),
                    (observed,reference))
    performance=read("performance")
    outcomes=0
    for r in performance:
        if r["cohort"]!="arriving_all" or float(r["retention"])!=1 or int(r["peers"])!=1 or int(r["batch_size"])!=0:
            continue
        stem=(r["dataset"],int(r["budget"]),r["policy"])
        m=vals[*stem,r["method"]]
        gain=100*(m[:,0]-vals[*stem,"mlp"][:,0])
        for name,sample in [("accuracy",m[:,0]),("macro_f1",m[:,1]),("gain_pp",gain)]:
            checks.test("report_seeds",int(r[name+"_splits"])==len(seeds))
            close("report_primary_mean",r[name+"_mean"],sample.mean())
            close("report_primary_sd",r[name+"_sd"],sample.std(ddof=1))
            h=t.ppf(.975,len(seeds)-1)*sample.std(ddof=1)/np.sqrt(len(seeds))
            close("report_mean_ci",r[name+"_ci_low"],sample.mean()-h)
            close("report_mean_ci",r[name+"_ci_high"],sample.mean()+h)
        outcomes+=1
    checks.test("report_complete_primary",outcomes==len(vals))
    placement=read("placement_effects")
    pvalues=[]
    for r in placement:
        ds,b,p = r["dataset"],int(r["budget"]),r["policy"]
        dif=100*(vals[ds,b,p,"cs"][:,0]-vals[ds,b,"random","cs"][:,0])
        if np.ptp(dif)>0:
            pv=ttest_1samp(dif,0.).pvalue
        else:
            pv=float(bool(dif[0]==0))
        for field,ref in [("difference_pp_mean",dif.mean()),("difference_pp_sd",dif.std(ddof=1)),("p_two_sided",pv)]:
            close("report_placement",r[field],ref)
        pvalues.append(pv)
    checks.test("report_placement_count",len(placement)==len(CFG["datasets"])*len(CFG["budgets"])*(len(CFG["policies"])-1))
    ranks=np.argsort(pvalues)
    running=0.
    for j,index in enumerate(ranks):
        running=max(running,min(1,pvalues[index]*(len(placement)-j)))
        close("report_holm_family",placement[index]["p_holm"],running)
    budgets=read("budget_vs_60")
    count=len(CFG["datasets"])*len(CFG["policies"])*(len(CFG["budgets"])-1)
    checks.test("report_budget_count",len(budgets)==count)
    for r in budgets:
        ds,b,p = r["dataset"],int(r["budget"]),r["policy"]
        dif=100*(vals[ds,b,p,"cs"][:,0]-vals[ds,60,p,"cs"][:,0])
        lower=dif.mean()-t.ppf(1-.05/count,len(dif)-1)*dif.std(ddof=1)/np.sqrt(len(dif))
        close("report_budget_mean",r["difference_pp_mean"],dif.mean())
        close("report_bonferroni_bound",r["simultaneous_lower_pp"],lower)
        checks.test("report_noninferiority_decision",(r["within_margin"].lower()=="true")==
                    bool(lower > -CFG["budget_margin_percentage_points"]))
    # Older report directories predate the one-SD sensitivity table.
    if (output/"budget_vs_60_one_sd.csv").exists():
        sensitivity = read("budget_vs_60_one_sd")
        keys = [(r["dataset"], int(r["budget"]), r["policy"]) for r in sensitivity]
        expected_keys = {(ds, b, p) for ds in CFG["datasets"] for b in CFG["budgets"] if b < 60
                         for p in CFG["policies"]}
        checks.test("report_one_sd_grid", len(keys) == count and set(keys) == expected_keys)
        for r, (ds, b, p) in zip(sensitivity, keys, strict=True):
            candidate = vals[ds,b,p,"cs"][:,0] * 100
            ref = vals[ds,60,p,"cs"][:,0] * 100
            n = len(ref)
            cutoff = ref.mean() - ref.std(ddof=1)
            gap = candidate.mean() - cutoff
            # Delete paired observations and recompute the entire statistic independently.
            samples = np.arange(n)
            estimates = []
            for i in samples:
                keep = samples != i
                estimates.append(candidate[keep].mean() - ref[keep].mean() + ref[keep].std(ddof=1))
            pseudo = n*gap - (n-1)*np.asarray(estimates)
            se = pseudo.std(ddof=1) / np.sqrt(n)
            lower = gap - t.isf(.05/count, n-1)*se
            fixed_lower = gap - t.isf(.05/count, n-1)*(candidate-ref).std(ddof=1)/np.sqrt(n)
            for field, observed in [
                ("paired_splits", n), ("mean_accuracy_pct", candidate.mean()),
                ("reference_mean_pct", ref.mean()), ("reference_sd_pp", ref.std(ddof=1)),
                ("accuracy_floor_pct", cutoff), ("mean_difference_from_60_pp", candidate.mean()-ref.mean()),
                ("mean_above_floor_pp", gap), ("paired_jackknife_se_pp", se),
                ("simultaneous_lower_above_floor_pp", lower), ("lower_above_floor_if_sd_fixed_pp", fixed_lower)]:
                close("report_one_sd_statistics", r[field], observed)
            checks.test("report_one_sd_mean_rule", (r["mean_within_one_sd"].lower()=="true") == (gap>=0))
            checks.test("report_one_sd_supported", (r["supported_within_one_sd"].lower()=="true") == (lower>0))
            checks.test("report_one_sd_fixed", (r["within_one_sd_if_sd_fixed"].lower()=="true") == (fixed_lower>0))
    return {"checks":dict(checks.counts),"checks_total":sum(checks.counts.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT,help="Directory containing the study databases")
    p.add_argument("--audit-file",type=Path,default=None,help="Default results/audit.json (partial uses audit_partial.json)")
    p.add_argument("--datasets",nargs="+",default=CFG["datasets"])
    p.add_argument("--device",default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--first",type=int,default=CFG["first_seed"])
    p.add_argument("--count",type=int,default=CFG["splits"])
    p.add_argument("--partial",action="store_true",help="Inspect completed seeds only; exploratory status")
    p.add_argument("--reports-only",action="store_true",help="Recompute final reported performance and paired contrasts")
    args=p.parse_args()
    if args.reports_only:
        report=check_reports(args.output)
        out=args.audit_file or args.output/"report_audit.json"
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
        print(f"Verified {report['checks_total']} aggregate values",flush=True)
        return
    torch.set_num_threads(1)
    checks=Checks()
    numerical_controls(checks,"cpu")
    whole_run=(set(args.datasets)==set(CFG["datasets"]) and args.first==CFG["first_seed"]
               and args.count==CFG["splits"] and not args.partial)
    report={"status":"complete" if whole_run else "subset","datasets":{},
            "scope":{"first":args.first,"count":args.count,
                     "float64_reference":"Record every representative metric discrepancy, including singleton label changes near ties.",
                     "representative_epoch":"First frozen seed, all budgets and placements; one spectral checkpoint per citation graph."}}
    for ds in args.datasets:
        if args.partial and not (args.output/f"{ds}.sqlite").exists():
            continue
        report["datasets"][ds]=audit_dataset(ds,range(args.first,args.first+args.count),args,checks)
        print(ds,report["datasets"][ds],flush=True)
    report["base"]=transductive_audit(checks,args)
    report["checks"]=dict(checks.counts)
    report["checks_total"]=sum(checks.counts.values())
    output=args.audit_file or args.output/("audit_partial.json" if args.partial else "audit.json")
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(f"{report['checks_total']} checks passed",flush=True)


if __name__=="__main__":
    main()
