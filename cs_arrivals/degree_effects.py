"""Within-arrival-degree placement effects, full batch with all visible edges.

For each split, the same arrivals with the same observed degree form each
band for every policy. Differences are alternative minus uniform in percentage
points. Summaries weight nonempty splits equally, retaining always-empty bands
as NA. The t intervals describe split variability and are unadjusted.
"""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
from scipy.stats import t

from .storage import CFG, OUT


def interval(values):
    """Mean and paired 95% interval over eligible splits."""
    if not len(values):
        return (None,None,None)
    avg = float(np.mean(values))
    if len(values)<2:
        return (avg,None,None)
    radius = t.ppf(.975,len(values)-1) * np.std(values,ddof=1) / np.sqrt(len(values))
    return avg,float(avg-radius),float(avg+radius)


def compile_effects(path,ds):
    rows = {}
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
        for seed,blob in db.execute("SELECT seed,result FROM evaluated ORDER BY seed"):
            payload = json.loads(zlib.decompress(blob))
            groups = {}
            for r in payload["groups"]:
                if (r["batch_size"]==0 and r["retention"]==1 and r["peers"]==1
                    and r["cohort"]=="arriving_all" and r["group"].startswith("degree_q")):
                    key = r["budget"],r["policy"],r["group"]
                    if key in groups:
                        raise ValueError(f"Unexpected repeated analysis arm in {ds}/{seed}: {key}")
                    groups[key] = r
            for budget in CFG["budgets"]:
                for policy in CFG["policies"]:
                    if policy=="random":
                        continue
                    for q in range(1,5):
                        band=f"degree_q{q}"
                        base=groups[budget,"random",band]
                        alt=groups[budget,policy,band]
                        n = alt["n"]
                        if base["n"]!=n:
                            raise ValueError("Placement comparisons must use identical test bands")
                        recs=rows.setdefault((budget,policy,band),[])
                        recs.append([seed,n,base["mlp_correct"],alt["mlp_correct"],base["cs_correct"],alt["cs_correct"]])
    result=[]
    for (budget,policy,band),records in rows.items():
        x=np.asarray(records,dtype=np.int64)
        if set(x[:,0])!=set(range(CFG["first_seed"],CFG["first_seed"]+CFG["splits"])):
            raise ValueError(f"Incomplete split set for {ds}/{budget}/{policy}/{band}")
        active = x[x[:,1]>0]
        rates = 100*active[:,2:]/active[:,1:2]
        m = rates[:,1]-rates[:,0]
        c = rates[:,3]-rates[:,2]
        rec=dict(dataset=ds,budget=budget,policy=policy,degree_band=band,
                 splits=len(x),eligible_nonempty_splits=len(active),mean_nodes=float(x[:,1].mean()))
        for j,name in enumerate(["mlp_random_accuracy_pct","mlp_policy_accuracy_pct",
                                 "cs_random_accuracy_pct","cs_policy_accuracy_pct"]):
            rec[name] = float(rates[:,j].mean()) if len(active) else None
        for name,delta in [("mlp_difference_pp",m),("cs_difference_pp",c),("extra_cs_gain_difference_pp",c-m)]:
            rec[name],rec[name+"_ci_low"],rec[name+"_ci_high"] = interval(delta)
        result.append(rec)
    return result


def write(output=OUT):
    records = []
    for ds in CFG["datasets"]:
        records.extend(compile_effects(output/f"{ds}.sqlite",ds))
    with (output/"degree_group_effects.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    write(parser.parse_args().output)
