"""Describe actual degree biases and quartile ties for every study split."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import ROOT, DATASETS, load_graph, build_split
from .storage import OUT


def describe(degree, cuts):
    n=len(degree)
    bands=np.searchsorted(cuts,degree,side="left")
    q=np.quantile(degree,[0,.25,.5,.75,.9,.99,1])
    counts=np.bincount(bands,minlength=4)
    return dict(nodes=n,mean_degree=degree.mean(),minimum_degree=q[0],degree_q25=q[1],median_degree=q[2],
                degree_q75=q[3],degree_q90=q[4],degree_q99=q[5],maximum_degree=q[6],
                existing_cut_q25=cuts[0],existing_cut_q50=cuts[1],existing_cut_q75=cuts[2],
                fraction_tied_at_old_cut1=np.mean(degree==cuts[0]),
                fraction_tied_at_old_cut2=np.mean(degree==cuts[1]),
                fraction_tied_at_old_cut3=np.mean(degree==cuts[2]),
                nonempty_degree_bands=np.count_nonzero(counts),
                **{f"fraction_degree_group_{i+1}":k/n for i,k in enumerate(counts)})


def plot_selection(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    palette={"random":("#424854","o","Uniform"),"degree_weighted":("#a94b00","^","Degree weighted"),
             "degree_coverage":("#126781","s","Degree coverage")}
    fig,axes=plt.subplots(2,3,figsize=(11,5.5),sharey=True,sharex=True)
    for ax,name in zip(axes.ravel(),DATASETS):
        data=[r for r in rows if r["dataset"]==name]
        reference=float(next(r["mean_degree"] for r in data if r["policy"]=="candidates"))
        for policy,(color,marker,label) in palette.items():
            arm=sorted((r for r in data if r["policy"]==policy),key=lambda r:int(r["budget"]))
            ax.plot([int(r["budget"]) for r in arm],[float(r["mean_degree"])/reference for r in arm],
                    color=color,marker=marker,markersize=4,label=label,lw=1.7)
        ax.axhline(1,color="#85858a",ls=":",lw=.8,zorder=-1)
        ax.set_title({"Rice31":"Rice31 (year)","AmazonPhoto":"Amazon Photo","AmazonRatings":"Amazon Ratings",
                      "RomanEmpire":"Roman Empire"}.get(name,name))
        ax.set_xticks([10,20,30,40,50,60])
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.018,.5,"Mean selected degree / mean eligible degree",rotation=90,va="center")
    fig.text(.5,.013,"Labeled training nodes (% of existing nodes)",ha="center")
    fig.suptitle("How label placement changes the degree of the training sample",y=.987,fontsize=15)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",bbox_to_anchor=(.5,.95),frameon=False)
    fig.tight_layout(rect=(.032,.04,1,.92))
    fig.savefig(output/"selection_degree_bias.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


def main():
    config=json.loads((ROOT/"config.json").read_text())
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output=parser.parse_args().output
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((ROOT.parent/"dataset_manifest.json").read_text(encoding="utf-8"))
    rows=[]
    for name in DATASETS:
        g=load_graph(name)
        manifest[name].update(nodes=g.n,unique_undirected_edges=g.adjacency.nnz//2,
                              class_counts=np.bincount(g.y).tolist(),features=g.x.shape[1])
        records=defaultdict(list)
        for seed in range(config["first_seed"],config["first_seed"]+config["splits"]):
            s=build_split(g,seed)
            deg=np.diff(g.adjacency[s.old][:,s.old].indptr)
            for key,ids in [((0,"existing"),s.old),((0,"candidates"),s.candidates),*s.train.items()]:
                records[key].append(describe(deg[np.searchsorted(s.old,ids)],s.degree_cutoffs))
        for (budget,policy),values in records.items():
            summary={k:np.mean([v[k] for v in values]) for k in values[0]}
            summary["sd_of_mean_degree"]=np.std([v["mean_degree"] for v in values],ddof=1)
            rows.append(dict(dataset=name,budget=budget,policy=policy,seeds=len(values),**summary))
    (output/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    with (output/"selection_degrees.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot_selection(rows, output)


if __name__=="__main__":
    main()
