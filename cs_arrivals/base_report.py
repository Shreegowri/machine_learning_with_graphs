"""Summarize the completed stratified transductive reference and prior reproduction."""
import argparse
import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
from scipy.stats import t

from .data import ROOT
from .storage import OUT


def main():
    config=json.loads((ROOT/"config.json").read_text())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="Directory containing base.sqlite")
    out=parser.parse_args().output.resolve()
    legacy=ROOT.parent/"references"/"base"
    old=list(csv.DictReader((legacy/"summary.csv").open(encoding="utf-8")))
    config_seeds=set(range(config["first_seed"],config["first_seed"]+config["splits"]))
    reference={"Cora":(87.39,88.55),"PubMed":(89.33,89.50)}
    db=sqlite3.connect((out/"base.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    table=[]
    audit={}
    for ds in reference:
        results={s:json.loads(data) for s,data in db.execute("SELECT seed,metadata FROM runs WHERE dataset=?",(ds,))}
        if set(results)!=config_seeds:
            raise RuntimeError(f"{ds}: needs all {len(config_seeds)} reference fits, available {len(results)}")
        for r in results.values():
            assert all(min(r["counts"][role])>0 for role in ["train","validation","test"])
            assert r["selected"]["method"]=="autoscale" and r["selected"]["steps"]==50
            assert r["settings"]["validation_in_propagation"] is False
        assert len(set(r["masks_sha256"] for r in results.values()))==len(results)
        for variant,access,ref in [("base","train",None),("cs_autoscale","train",reference[ds][0]),
                                   ("cs_autoscale","train_plus_validation_smoothing",reference[ds][1])]:
            r=next(r for r in old if (r["dataset"],r["model"],r["variant"],r["label_access"])==
                   (ds,"mlp_spectral",variant,access))
            table.append(dict(dataset=ds,experiment="original 10, unstratified",model=variant,seed_labels=access,
                              runs=int(r["accuracy_runs"]),paper_accuracy_pct=ref,accuracy_pct=100*float(r["accuracy_mean"]),
                              accuracy_sd_pp=100*float(r["accuracy_std"]),macro_f1=float(r["macro_f1_mean"])))
        for variant,m in [("base","mlp"),("cs_autoscale","cs")]:
            x=100*np.array([r[m+"_accuracy"] for r in results.values()])
            f=[r[m+"_macro_f1"] for r in results.values()]
            table.append(dict(dataset=ds,experiment="final 100, stratified",model=variant,seed_labels="train",runs=len(x),
                              paper_accuracy_pct=reference[ds][0] if m=="cs" else None,accuracy_pct=x.mean(),
                              accuracy_sd_pp=x.std(ddof=1),macro_f1=np.mean(f)))
        diff=np.array([r["cs_accuracy"]-r["mlp_accuracy"] for r in results.values()])*100
        m=diff.mean(); h=t.ppf(.975,len(diff)-1)*diff.std(ddof=1)/np.sqrt(len(diff))
        audit[ds]=dict(splits=len(results),cs_minus_mlp_pp=m,paired_95ci_pp=[m-h,m+h],
                       median_fit_and_tune_seconds=np.median([r["runtime_seconds"] for r in results.values()]),
                       every_class_every_role=True)
    db.close()
    with (out/"base_summary.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    descriptions=[ "# Transductive Cora and PubMed reference", "",
        "In the new stratified reference each seed uses its full arrival cohort as the test set. All topology is visible when computing the original 128 spectral coordinates and during C&S, as required in a transductive reproduction. The MLP receives raw features concatenated with the spectral coordinates. Training uses 60% of **all** nodes. The final arrival study's 60% budget uses 60% of **existing** nodes (approximately 48% of all nodes). Their feature sets, graph visibility and labeled budgets therefore differ. The shared target identities enable paired evaluation but do not isolate the cost of withholding edges.",
        "", "The final reference uses 300 epochs, two 64-wide hidden layers, BatchNorm, ReLU, dropout 0.5 and Adam 0.01. The selected epoch maximizes validation accuracy, breaking ties by validation cross-entropy. Validation selects the correction and smoothing strengths jointly over the original six-by-six Autoscale grid. Each stage runs 50 iterations. Only training labels propagate in the new 100-seed runs. The original ten-seed reproduction is preserved, including its separate Table 4 variant.", "",
        "| Dataset | Original paper Table 2 | Original reproduction, 10 splits | Final stratified reference, 100 splits | Paired C&S gain over same MLP, percentage points [95% interval] |",
        "|---|---:|---:|---:|---:|" ]
    for ds in reference:
        rows=[r for r in table if r["dataset"]==ds and r["model"]=="cs_autoscale" and r["seed_labels"]=="train"]
        r10,r100=rows
        a=audit[ds]
        descriptions.append(f"| {ds} | {reference[ds][0]:.2f}% | {r10['accuracy_pct']:.2f} ± {r10['accuracy_sd_pp']:.2f} | {r100['accuracy_pct']:.2f} ± {r100['accuracy_sd_pp']:.2f} | {a['cs_minus_mlp_pp']:+.2f} [{a['paired_95ci_pp'][0]:+.2f}, {a['paired_95ci_pp'][1]:+.2f}] |")
    descriptions += ["","SD reflects seed-to-seed variation in test accuracy on this graph. The paired Student-t intervals refer to Monte Carlo variation across the assigned splits and training randomization, conditional on the observed graph. The percentages reported for the paper refer to the supplied arXiv v2 tables.",
        "", "[Original reproduction and ablations](references/base/REPORT.md) · [Full comparison including Table 4 access](results/base_summary.csv) · [Per-seed results and representative model checkpoints](results/base.sqlite)", ""]
    (out.parent/"BASE_REFERENCE.md").write_text("\n".join(descriptions),encoding="utf-8")
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
