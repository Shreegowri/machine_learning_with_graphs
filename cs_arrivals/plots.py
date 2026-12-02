"""Figures for the completed empirical study. Source numbers are in results/*.csv."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from .storage import CFG, OUT


COLORS={"random":"#2a5a99","degree_weighted":"#b45527","degree_coverage":"#26806f"}
LABELS={"random":"Random","degree_weighted":"Degree weighted","degree_coverage":"Degree coverage"}


def finish(fig,folder,name,title,subtitle):
    fig.suptitle(title,x=.07,y=.985,ha="left",size=17,weight="bold")
    fig.text(.07,.931,subtitle,ha="left",va="top",size=10,color="#374858")
    fig.savefig(folder/f"{name}.png",dpi=170,bbox_inches="tight",pad_inches=.18)
    fig.savefig(folder/f"{name}.pdf",bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def draw(output=OUT):
    folder=Path(output)/"figures"
    folder.mkdir(exist_ok=True)
    perf=pd.read_csv(output/"performance.csv")
    eff=pd.read_csv(output/"placement_effects.csv")
    subgroup=pd.read_csv(output/"subgroup_accuracy.csv")
    corr=pd.read_csv(output/"node_error_correlations.csv")
    primary=perf.query("batch_size==0 and retention==1 and peers==1 and cohort=='arriving_all'")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left","pdf.fonttype":42})
    for metric in ("budget","placement"):
        fig,axes=plt.subplots(2,3,figsize=(12.8,7.8))
        fig.subplots_adjust(top=.83,bottom=.14,wspace=.23,hspace=.46,left=.07,right=.98)
        for ax,ds in zip(axes.flat,CFG["datasets"]):
            for pol,color in COLORS.items():
                if metric=="budget":
                    rows=primary.query("dataset==@ds and method=='cs' and policy==@pol").sort_values("budget")
                    ax.plot(rows.budget,100*rows.accuracy_mean,marker="o",ms=4,label=LABELS[pol],color=color)
                    ax.fill_between(rows.budget,100*rows.accuracy_ci_low,100*rows.accuracy_ci_high,color=color,alpha=.12)
                elif pol!="random":
                    rows=eff.query("dataset==@ds and policy==@pol").sort_values("budget")
                    ax.plot(rows.budget,rows.difference_pp_mean,marker="o",ms=4,label=LABELS[pol],color=color)
                    ax.fill_between(rows.budget,rows.difference_pp_ci_low,rows.difference_pp_ci_high,color=color,alpha=.18)
            if metric=="budget":
                m=primary.query("dataset==@ds and method=='mlp' and policy=='random'").sort_values("budget")
                ax.plot(m.budget,100*m.accuracy_mean,ls="--",color="#56616a",label="MLP, random labels")
            else:
                ax.axhline(0,color="#555555",lw=.7,ls="--"); ax.axhspan(-1,1,color="#dddddd",alpha=.26,zorder=-5)
            ax.set_title(ds,weight="bold");ax.set_xticks(CFG["budgets"]);ax.grid(axis="y",alpha=.18)
        axes[0,0].set_ylabel("Arrival accuracy (%)" if metric=="budget" else "Difference (points)")
        axes[1,0].set_ylabel(axes[0,0].get_ylabel())
        fig.text(.50,.085,"Training labels (% of existing nodes)",ha="center")
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=4,frameon=False)
        finish(fig,folder,metric,"Arrival accuracy at six annotation budgets" if metric=="budget" else "Effect of degree-based label placement",
               "Full arrival batch, all edges. Shading shows 95% Monte Carlo intervals for the mean over random splits."
               if metric=="budget" else "Full arrival batch, all edges. Differences against random labels at equal class quotas. Shading shows 95% paired intervals.")
    fig,axes=plt.subplots(2,3,figsize=(12.8,7.8))
    fig.subplots_adjust(top=.83,bottom=.14,wspace=.23,hspace=.46,left=.07,right=.98)
    visible=perf.query("cohort=='arriving_all' and batch_size==0 and policy=='random' and method=='cs'")
    for ax,ds in zip(axes.flat,CFG["datasets"]):
        for r,p,label,color,style in [(0,0,"No edges","#666666","--"),(.25,0,"25% cross, no peers","#b45527",":"),
                                       (.25,1,"25% cross + peers","#26806f","-."),(1,1,"All edges","#2a5a99","-")]:
            sub=visible.query("dataset==@ds and retention==@r and peers==@p").sort_values("budget")
            ax.plot(sub.budget,100*sub.accuracy_mean,marker="o",ms=3,c=color,ls=style,label=label)
        ax.set_title(ds,weight="bold");ax.grid(axis="y",alpha=.18);ax.set_xticks(CFG["budgets"])
    for ax in axes[:,0]: ax.set_ylabel("Arrival accuracy (%)")
    fig.text(.50,.085,"Training labels (% of existing nodes)",ha="center")
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc="lower center",ncol=4,frameon=False)
    finish(fig,folder,"budget_and_edges","Annotation budgets under different edge availability",
           "Uniform class-controlled training labels. Full arrival cohort. Cross edges join arrivals to existing nodes.")
    panel=perf.query("budget==30 and policy=='random' and cohort=='arriving_matched' and method=='cs'")
    matrix=[]; layouts=[(1,0),(16,0),(16,1),(0,0),(0,1)]
    for ds in CFG["datasets"]:
        rows=panel[panel.dataset==ds].set_index(["batch_size","peers","retention"])
        matrix.append(np.array([[rows.loc[k,p,r]["gain_pp_mean"] for r in (0.,.25,1.)] for k,p in layouts]))
    high=max(1,float(np.ceil(np.nanmax(np.abs(matrix)))))
    fig,axes=plt.subplots(2,3,figsize=(12.8,8.6))
    fig.subplots_adjust(top=.84,bottom=.07,left=.12,right=.92,wspace=.53,hspace=.41)
    for ax,ds,m in zip(axes.flat,CFG["datasets"],matrix):
        im=ax.imshow(m,cmap="RdBu",norm=TwoSlopeNorm(vcenter=0,vmin=-high,vmax=high),aspect="auto")
        ax.set_title(ds,weight="bold")
        ax.set_xticks(range(3),["0%","25%","100%"]);ax.set_yticks(range(5),["One","16 · no peers","16 · peers","All · no peers","All · peers"])
        for (i,j),v in np.ndenumerate(m):
            ax.text(j,i,f"{v:+.1f}",ha="center",va="center",color="white" if abs(v)/high>.62 else "#16191d")
    fig.colorbar(im,ax=axes,shrink=.66,pad=.025,label="C&S minus MLP (accuracy points)")
    fig.text(.48,.014,"Available arrival-to-existing edges",ha="center")
    finish(fig,folder,"arrival_protocols","When can an arriving node benefit from the graph?",
           "Random labels at 30%. Each panel compares the same 32 class-stratified targets per split.")
    gs=subgroup.query("budget==30 and policy=='random' and cohort=='arriving_all' and batch_size==0 and retention==.25 and peers==1")
    cc=corr.query("budget==30 and policy=='random' and cohort=='arriving_all' and batch_size==0 and retention==.25 and peers==1 and group=='all'")
    fig,axes=plt.subplots(2,3,figsize=(12.8,8))
    fig.subplots_adjust(top=.83,bottom=.11,wspace=.23,hspace=.46,left=.07,right=.98)
    for ax,ds in zip(axes.flat,CFG["datasets"]):
        rows=gs[gs.dataset==ds].set_index("group").reindex(["h_low","h_mid","h_high","isolated"])
        vals=(1-rows.cs_mean)*100
        ax.bar(range(4),vals,color=["#97563a","#c47d52","#477f79","#8b8d93"],width=.66)
        ax.set_xticks(range(4),["<.25",".25–.75","≥.75","Isolate"])
        ax.set_ylim(0,100);ax.grid(axis="y",alpha=.18)
        ax.set_title(f"{ds}    ρ = {cc.loc[cc.dataset==ds,'rho_h_error_mean'].iloc[0]:+.2f}",weight="bold")
        for j,v in enumerate(vals):
            if np.isfinite(v): ax.text(j,v+2,f"{v:.0f}%",ha="center",size=9)
            else: ax.text(j,3,"n/a",ha="center",size=8,color="#666666")
    axes[0,0].set_ylabel("C&S classification error (%)");axes[1,0].set_ylabel("C&S classification error (%)")
    fig.text(.5,.035,"Fraction of observed neighbors sharing the arrival’s class",ha="center")
    finish(fig,folder,"local_homophily","Local class agreement and arrival error",
           "Random labels at 30%, full batch, 25% cross edges + peers. ρ is the mean within-split Spearman correlation on nonisolates.")
    edges=pd.read_csv(output/"community_edges.csv")
    e=edges.query("cohort=='arriving_all' and retention==.25 and peers==1")
    inside=e.query("definition=='louvain' and community=='eligible_groups'").set_index("dataset").reindex(CFG["datasets"])
    rice=e.query("dataset=='Rice31' and definition=='observed' and community!='eligible_groups'").sort_values("community")
    fig,(a,b)=plt.subplots(1,2,figsize=(12.4,6.3))
    fig.subplots_adjust(left=.12,right=.97,top=.78,bottom=.18,wspace=.58)
    for ax,rows,labels,first,second,names,title in [
        (a,inside,inside.index,"internal_h_mean","boundary_h_mean",("Inside group","Across boundary"),"Detected communities"),
        (b,rice,[f"Group {g}  (n≈{n:.0f})" for g,n in zip(rice.community,rice.n_mean)],"internal_h_mean","error_mean",("Within-group same-year edges","Arrival error"),"Recorded residences at Rice")]:
        yy=np.arange(len(rows))
        x1=100*rows[first].to_numpy();x2=100*rows[second].to_numpy()
        ax.hlines(yy,np.minimum(x1,x2),np.maximum(x1,x2),color="#ccd2d5",lw=2)
        ax.scatter(x1,yy,c="#24746d",s=48,label=names[0],zorder=3)
        ax.scatter(x2,yy,c="#b15b31",marker="D",s=35,label=names[1],zorder=3)
        ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(-2,102);ax.set_xlabel("Percent")
        ax.set_title(title,weight="bold");ax.grid(axis="x",alpha=.2)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),fontsize=9,frameon=False,ncol=1)
    finish(fig,folder,"community_homophily","Class agreement within and between communities",
           "Random labels at 30%, full batch, 25% cross edges + peers. Groups need at least five test arrivals in a split.")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    draw(parser.parse_args().output)
