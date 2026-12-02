"""Produce aggregate tables and figures from compact per-graph databases."""
from collections import defaultdict
from pathlib import Path
import argparse
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import t

from .storage import CFG, OUT, unpack


PROTOCOL = ["batch_size","retention","peers","cohort"]
ARM = ["dataset","budget","policy",*PROTOCOL]
SCORE = [*ARM,"method"]
POLICIES = CFG["policies"]


class Moments:
    def __init__(self):
        self.bins = {}

    def add(self,key,metrics):
        acc=self.bins.setdefault(key,{})
        for col,val in metrics.items():
            if val is None or not np.isfinite(val):
                continue
            n,mean,s=acc.get(col,(0,0.,0.))
            diff=val-mean
            mean += diff/(n+1)
            acc[col]=(n+1,mean,s+diff*(val-mean))

    def frame(self,cols):
        rows=[]
        for key,acc in sorted(self.bins.items()):
            row=dict(zip(cols,key))
            for col,(n,mean,s) in acc.items():
                row.update({f"{col}_mean":mean,f"{col}_sd":np.sqrt(max(0,s)/(n-1)) if n>1 else np.nan,f"{col}_splits":n})
            rows.append(row)
        return pd.DataFrame(rows)


def read(output,require_complete):
    scores=[]; structures=[]; community=[]; settings=[]
    group_stats,cor_stats,comm_edges = Moments(),Moments(),Moments()
    for ds in CFG["datasets"]:
        path=output/f"{ds}.sqlite"
        if not path.exists():
            if require_complete: raise ValueError(f"Missing {ds}")
            continue
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
            have={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            seeds=[r[0] for r in db.execute("SELECT seed FROM evaluated ORDER BY seed")]
            if require_complete and len(seeds)!=CFG["splits"]: raise ValueError(f"{ds}: {len(seeds)} evaluated splits")
            for seed in seeds:
                main=unpack(db.execute("SELECT result FROM evaluated WHERE seed=?",(seed,)).fetchone()[0])
                row=db.execute("SELECT result FROM crossed WHERE seed=?",(seed,)).fetchone() if "crossed" in have else None
                if require_complete and not row: raise ValueError(f"{ds}/{seed}: missing fully crossed evaluation")
                mets={}
                for rec in main["scores"]+(unpack(row[0])["scores"] if row else []):
                    key=(ds,rec["budget"],rec["policy"],*(rec[k] for k in PROTOCOL),rec["method"])
                    if key not in mets: mets[key]=(seed,rec["n"],rec["accuracy"],rec["macro_f1"])
                scores.extend((*key,*marks) for key,marks in mets.items())
                for rec in main["groups"]:
                    k=(ds,rec["budget"],rec["policy"],*(rec[c] for c in PROTOCOL),rec["group"])
                    n=rec["n"]
                    group_stats.add(k,dict(n=n,mlp=rec["mlp_correct"]/n if n else None,cs=rec["cs_correct"]/n if n else None,
                                           gain_pp=100*(rec["cs_correct"]-rec["mlp_correct"])/n if n else None))
                for rec in main["correlations"]:
                    k=(ds,rec["budget"],rec["policy"],*(rec[c] for c in PROTOCOL),rec["group"])
                    cor_stats.add(k,{c:rec[c] for c in ["n","rho_h_error","rho_h_mlp_error","rho_h_gain"]})
                structures.extend(dict(dataset=ds,seed=seed,**r) for r in main["structure"])
                community.extend(dict(dataset=ds,seed=seed,**r) for r in main["community_summary"])
                grouped=defaultdict(lambda:np.zeros(6))
                for r in main["communities"]:
                    key=(ds,r["retention"],r["peers"],r["cohort"],r["definition"])
                    grouped[key] += [r[c] for c in ["internal_same","internal_edges","boundary_same","boundary_edges","old_internal_same","old_internal_edges"]]
                    if r["definition"]=="observed":
                        k=key+(str(r["community"]),)
                        comm_edges.add(k,dict(n=r["n"],error=1-r["cs_correct"]/r["n"],internal_h=r["internal_same"]/r["internal_edges"] if r["internal_edges"] else None))
                for k,(hi,ni,hb,nb,ho,no) in grouped.items():
                    comm_edges.add(k+("eligible_groups",),dict(internal_h=hi/ni if ni else None,boundary_h=hb/nb if nb else None,
                                                             internal_h_before=ho/no if no else None))
                settings.extend(dict(dataset=ds,seed=seed,**s) for s in main["settings"])
    df=pd.DataFrame(scores,columns=[*SCORE,"seed","n","accuracy","macro_f1"])
    if not len(df): raise ValueError("No evaluated splits")
    return df,group_stats.frame([*ARM,"group"]),cor_stats.frame([*ARM,"group"]),pd.DataFrame(structures),pd.DataFrame(community),comm_edges.frame(["dataset","retention","peers","cohort","definition","community"]),pd.DataFrame(settings)


def mean_sd(frame,keys,values):
    x=frame.groupby(keys,sort=True)[values].agg(["mean","std","count"])
    x.columns=[a+"_"+{"std":"sd","count":"splits"}.get(b,b) for a,b in x.columns]
    return x.reset_index()


def interval(table,metric):
    n=table[metric+"_splits"]
    half=t.ppf(.975,n-1)*table[metric+"_sd"]/np.sqrt(n)
    table[metric+"_ci_low"]=table[metric+"_mean"]-half
    table[metric+"_ci_high"]=table[metric+"_mean"]+half


def holm(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan)
    idx=np.flatnonzero(np.isfinite(p)); order=idx[np.argsort(p[idx])]
    out[order]=np.minimum(1,np.maximum.accumulate((len(order)-np.arange(len(order)))*p[order]))
    return out


def paired_summary(frame,keys):
    d=mean_sd(frame,keys,["difference_pp"])
    interval(d,"difference_pp")
    m=d.difference_pp_mean.to_numpy(); sd=d.difference_pp_sd.to_numpy(); n=d.difference_pp_splits.to_numpy()
    with np.errstate(divide="ignore",invalid="ignore"):
        z=np.where(sd>0,m/(sd/np.sqrt(n)),np.where(m==0,0,np.sign(m)*np.inf))
    d["p_two_sided"]=2*t.sf(abs(z),n-1)
    return d


def one_sd_budget_comparisons(primary):
    """Compare each mean accuracy with its own policy's 60% mean minus one split SD."""
    budgets = CFG["budgets"]
    datasets = CFG["datasets"]
    seeds = range(CFG["first_seed"], CFG["first_seed"] + CFG["splits"])
    arms = primary.groupby(["dataset", "policy"])
    if set(arms.groups) != {(dataset, policy) for dataset in datasets for policy in POLICIES}:
        raise ValueError("The one-SD analysis needs every dataset and policy")
    family_size = len(arms) * (len(budgets) - 1)
    n = len(seeds)
    critical = t.ppf(1 - .05 / family_size, n - 1)
    result = []
    for (dataset, policy), arm in arms:
        accuracy = arm.pivot(index="seed", columns="budget", values="accuracy").sort_index()
        if list(accuracy.index) != list(seeds) or set(accuracy.columns) != set(budgets):
            raise ValueError(f"Incomplete budget comparisons for {dataset}/{policy}")
        if not np.isfinite(accuracy.to_numpy()).all() or arm.groupby("seed")["n"].nunique().ne(1).any():
            raise ValueError(f"Incomplete or unpaired arrival cohorts for {dataset}/{policy}")
        reference = 100 * accuracy[60].to_numpy()
        mean_60 = reference.mean()
        sd_60 = reference.std(ddof=1)
        # Estimate uncertainty in the reference SD and the mean difference jointly.
        deleted_sd = np.array([np.delete(reference, i).std(ddof=1) for i in range(n)])
        for budget in budgets:
            if budget == 60:
                continue
            candidate = 100 * accuracy[budget].to_numpy()
            differences = candidate - reference
            gap = differences.mean() + sd_60
            deleted_gap = (differences.sum() - differences) / (n - 1) + deleted_sd
            se = np.sqrt((n - 1) / n * np.square(deleted_gap - deleted_gap.mean()).sum())
            lower = gap - critical * se
            fixed_sd_lower = gap - critical * differences.std(ddof=1) / np.sqrt(n)
            result.append(dict(
                dataset=dataset, policy=policy, budget=budget, paired_splits=n,
                mean_accuracy_pct=candidate.mean(), reference_mean_pct=mean_60,
                reference_sd_pp=sd_60, accuracy_floor_pct=mean_60 - sd_60,
                mean_difference_from_60_pp=differences.mean(), mean_above_floor_pp=gap,
                mean_within_one_sd=gap >= 0, paired_jackknife_se_pp=se,
                simultaneous_lower_above_floor_pp=lower, supported_within_one_sd=lower > 0,
                lower_above_floor_if_sd_fixed_pp=fixed_sd_lower, within_one_sd_if_sd_fixed=fixed_sd_lower > 0,
            ))
    return pd.DataFrame(result)


def build(output,require_complete=True):
    d,groups,corr,structure,community,comm_edges,settings=read(output,require_complete)
    mlp=d[d.method=="mlp"][[*ARM,"seed","accuracy"]].rename(columns={"accuracy":"mlp_accuracy"})
    d=d.merge(mlp,on=[*ARM,"seed"],validate="many_to_one")
    d["gain_pp"]=100*(d.accuracy-d.mlp_accuracy)
    performance=mean_sd(d,SCORE,["n","accuracy","macro_f1","gain_pp"])
    for metric in ["accuracy","macro_f1","gain_pp"]: interval(performance,metric)
    primary=d.query("batch_size==0 and retention==1 and peers==1 and cohort=='arriving_all' and method=='cs'").copy()
    replication=primary.groupby(["dataset","budget","policy"]).accuracy.agg(
        splits="count",mean="mean",split_sd="std",split_p05=lambda x:x.quantile(.05),
        median="median",split_p95=lambda x:x.quantile(.95)).reset_index()
    replication["mc95_half_width"]=t.ppf(.975,replication.splits-1)*replication.split_sd/np.sqrt(replication.splits)
    r=primary.query("policy=='random'")[["dataset","seed","budget","accuracy"]].rename(columns={"accuracy":"baseline"})
    contrast=primary.query("policy!='random'").merge(r,on=["dataset","seed","budget"],validate="many_to_one")
    contrast["difference_pp"]=100*(contrast.accuracy-contrast.baseline)
    placement=paired_summary(contrast,["dataset","budget","policy"])
    placement["p_holm"]=holm(placement.p_two_sided)
    r=primary.query("budget==60")[["dataset","seed","policy","accuracy"]].rename(columns={"accuracy":"baseline"})
    diff=primary.query("budget<60").merge(r,on=["dataset","seed","policy"],validate="many_to_one")
    diff["difference_pp"]=100*(diff.accuracy-diff.baseline)
    savings=paired_summary(diff,["dataset","budget","policy"]).drop(columns="p_two_sided")
    n=savings.difference_pp_splits
    family=len(CFG["datasets"])*len(POLICIES)*(len(CFG["budgets"])-1)
    savings["simultaneous_lower_pp"]=savings.difference_pp_mean-t.ppf(1-.05/family,n-1)*savings.difference_pp_sd/np.sqrt(n)
    savings["within_margin"]=savings.simultaneous_lower_pp>-CFG["budget_margin_percentage_points"]
    # Full peer-enabled versus peer-disabled and batch-size contrasts are paired on the same panel.
    q=d.query("cohort=='arriving_matched' and method=='cs'").copy()
    contrasts=[]
    for name,left,right,keys in [
        ("peers_on_minus_off",q.query("peers==1"),q.query("peers==0"),["dataset","seed","budget","policy","batch_size","retention"]),
        ("full_minus_16",q.query("batch_size==0"),q.query("batch_size==16"),["dataset","seed","budget","policy","peers","retention"]),
        ("full_minus_single",q.query("batch_size==0 and peers==0"),q.query("batch_size==1"),["dataset","seed","budget","policy","peers","retention"])]:
        c=left.merge(right[keys+["accuracy"]].rename(columns={"accuracy":"comparison"}),on=keys,validate="many_to_one")
        c["difference_pp"]=100*(c.accuracy-c.comparison)
        if len(c): contrasts.append(paired_summary(c,[k for k in keys if k!="seed"]).assign(contrast=name))
    protocols=pd.concat(contrasts,ignore_index=True) if contrasts else pd.DataFrame()
    cols=["old_edges","cross_edges","peer_edges","old_h","cross_h","peer_h","graph_h_after","graph_h_change","existing_node_h_change","arriving_node_h","isolates"]
    graphs=mean_sd(structure,["dataset","batch_size","retention","peers"],cols)
    comm=mean_sd(community,["dataset","cohort","retention","peers","definition"],["eligible","eligible_nodes","unknown_nodes","rho_internal_h_error"])
    tables=dict(performance=performance,split_variability=replication,placement_effects=placement,budget_vs_60=savings,protocol_contrasts=protocols,
                subgroup_accuracy=groups,node_error_correlations=corr,graph_homophily=graphs,community_summary=comm,
                community_edges=comm_edges,propagation_choices=settings.groupby(["dataset","budget","ac","asm"]).size().reset_index(name="splits"))
    if require_complete:
        tables["budget_vs_60_one_sd"] = one_sd_budget_comparisons(primary)
    for name,frame in tables.items():
        frame.to_csv(output/(name+".csv"),index=False,float_format="%.9g")
    from .interactions import write
    write(d,output)
    return tables


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--partial",action="store_true")
    a=p.parse_args()
    build(a.output,not a.partial)
