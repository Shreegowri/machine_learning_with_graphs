"""Exploratory *paired* contrasts throughout the factorial protocol design.

conditional_effects.csv contains each placement's accuracy minus uniform at the
same budget and each smaller budget minus 60% under the same placement. The
columns distinguish movement in C&S, base MLP, and their difference (C&S gain).
effect_interactions.csv contrasts paired policy effects again, (i) at 10% minus
60% labels and (ii) with all available edges minus with no arrival edges. For
singleton arrivals the full-visibility protocol naturally has no peer edges.
All estimands use identical evaluation node IDs within each split. Intervals
use split-to-split variability on the fixed graph, pointwise and unadjusted.
"""
import numpy as np
import pandas as pd
from scipy.stats import t


CONDITION = ["batch_size","retention","peers","cohort"]
VALUE = ["cs_pp","mlp_pp","extra_cs_gain_pp"]
KEY = ["dataset","budget","policy",*CONDITION]


def _contrast(left, right, match):
    ref = right[match+["n",*VALUE]].rename(columns={k:"ref_"+k for k in ["n",*VALUE]})
    merged = left.merge(ref,on=match,validate="many_to_one")
    if not (merged["n"]==merged["ref_n"]).all():
        raise ValueError("Paired comparison includes different test population sizes")
    for k in VALUE:
        merged[k] -= merged["ref_"+k]
    return merged[[*KEY,"seed","n",*VALUE]]


def _summary(parts):
    cols = ["contrast",*KEY]
    parts = pd.concat(parts,ignore_index=True)
    if parts.duplicated(cols+["seed"]).any():
        raise ValueError("Duplicated split in paired contrasts")
    grouped = parts.groupby(cols,sort=True)
    frame = grouped["seed"].count().rename("paired_splits").to_frame()
    for k in VALUE:
        arr = grouped[k].agg(["mean","std"])
        margin = t.ppf(.975,frame.paired_splits-1)*arr["std"]/np.sqrt(frame.paired_splits)
        frame[k+"_mean"] = arr["mean"]
        frame[k+"_sd"] = arr["std"]
        frame[k+"_ci_low"] = arr["mean"]-margin
        frame[k+"_ci_high"] = arr["mean"]+margin
    return frame.reset_index()


def write(d,output):
    cs = d.loc[d.method=="cs",[*KEY,"seed","n","accuracy","mlp_accuracy","gain_pp"]].copy()
    cs["cs_pp"] = 100*cs["accuracy"]
    cs["mlp_pp"] = 100*cs["mlp_accuracy"]
    cs["extra_cs_gain_pp"] = cs["gain_pp"]
    p = _contrast(cs[cs.policy!="random"],cs[cs.policy=="random"],
                  ["seed","dataset","budget",*CONDITION])
    b = _contrast(cs[cs.budget<60],cs[cs.budget==60],
                  ["seed","dataset","policy",*CONDITION])
    conditional = _summary([p.assign(contrast="policy_minus_random"),
                            b.assign(contrast="budget_minus_60")])
    g = _contrast(p[p.budget==10],p[p.budget==60],["seed","dataset","policy",*CONDITION])
    # Identical arriving cohort across information conditions. Comparing
    # full and no-edge existing-test performance would answer a different question.
    arr = p[p.cohort!="existing_test"]
    on = arr[(arr.retention==1) & ((arr.peers==1)|(arr.batch_size==1))]
    off = arr[(arr.retention==0) & (arr.peers==0)]
    v = _contrast(on,off,["seed","dataset","budget","policy","batch_size","cohort"])
    interaction = _summary([g.assign(contrast="placement_gap_at_10_minus_at_60"),
                            v.assign(contrast="placement_gap_all_edges_minus_no_edges")])
    conditional.to_csv(output/"conditional_effects.csv",index=False,float_format="%.9g")
    interaction.to_csv(output/"effect_interactions.csv",index=False,float_format="%.9g")
