"""Build the readable tables from the audited aggregate CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .storage import CFG, OUT


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|",
                       *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def txt(x,fmt=".2f"):
    return format(float(x),fmt) if pd.notna(x) else "undefined"


def delta(row):
    return f"{row.difference_pp_mean:+.2f} [{row.difference_pp_ci_low:+.2f}, {row.difference_pp_ci_high:+.2f}]"


def make(output=OUT):
    output = Path(output).resolve()
    def read(name):
        return pd.read_csv(output/(name+".csv"))
    ds=CFG["datasets"]; bs=CFG["budgets"]; policies=CFG["policies"]
    perf=read("performance")
    if not (perf.accuracy_splits==100).all() or len(perf)!=len(ds)*972:
        raise ValueError("Every crossed cell needs 100 splits before producing final findings")
    primary=perf.query("batch_size==0 and retention==1 and peers==1 and cohort=='arriving_all' and method=='cs'").set_index(["dataset","policy","budget"])
    existing=perf.query("batch_size==0 and retention==1 and peers==1 and cohort=='existing_test' and method=='cs' and budget==30 and policy=='random'").set_index('dataset')
    bands=read('subgroup_accuracy').query("batch_size==0 and retention==1 and peers==1 and cohort=='arriving_all' and budget==30 and policy=='random'").set_index(['dataset','group'])
    placement_bands=read('degree_group_effects').set_index(['dataset','budget','policy','degree_band'])
    place=read("placement_effects").set_index(["dataset","policy","budget"])
    savings=read("budget_vs_60").set_index(["dataset","policy","budget"])
    one_sd=read("budget_vs_60_one_sd").set_index(["dataset","policy","budget"])
    protocol=read("protocol_contrasts").query("policy=='random' and budget==30")
    structure=read("graph_homophily").query("batch_size==0 and retention==.25 and peers==1").set_index("dataset")
    correlations=read("node_error_correlations").query("budget==30 and policy=='random' and batch_size==0 and retention==.25 and peers==1 and group=='all'").set_index(["dataset","cohort"])
    cs=read("community_summary").query("retention==.25 and peers==1 and cohort=='arriving_all'").set_index(["dataset","definition"])
    edge=read("community_edges").query("retention==.25 and peers==1 and cohort=='arriving_all' and community=='eligible_groups'").set_index(["dataset","definition"])
    matched=perf.query("budget==30 and policy=='random' and cohort=='arriving_matched' and method=='cs'").set_index(["dataset","batch_size","retention","peers"])
    def front(d, p, passes=savings.within_margin):
        return next(b for b in bs if all(passes.at[(d,p,k)] for k in bs if b <= k < 60))

    def sd_budgets(d, p):
        by_mean = front(d, p, one_sd.mean_within_one_sd)
        supported = front(d, p, one_sd.supported_within_one_sd)
        return f"{by_mean}% / {supported}%"
    random_gains=primary.xs(("random",30),level=("policy","budget")).gain_pp_mean
    peer_only={d:100*(matched.loc[(d,0,0,1)].accuracy_mean-matched.loc[(d,0,0,0)].accuracy_mean) for d in ds}
    hom=correlations.xs("arriving_all",level="cohort").rho_h_error_mean
    selected=read("propagation_choices")
    roman_zero=int(selected.query("dataset=='RomanEmpire' and budget==30 and ac==0 and asm==0").splits.sum())
    sig=place.loc[(place.p_holm<.05)]
    meaningful=sig.loc[sig.difference_pp_mean.abs()>=1]
    frontier=", ".join(f"{d} {front(d,'random')}%" for d in ds)
    examples=[]
    for pol in ("degree_weighted","degree_coverage"):
        sub=place.xs(pol,level="policy")
        i=sub.difference_pp_mean.idxmax()
        j=sub.difference_pp_mean.idxmin()
        name=pol.replace("_"," ")
        examples.append(f"For {name}, the largest mean change was {sub.loc[i].difference_pp_mean:+.2f} points on {i[0]} at {i[1]}%, and the smallest was {sub.loc[j].difference_pp_mean:+.2f} on {j[0]} at {j[1]}%.")
    lines=["# Correct & Smooth for newly arriving nodes",
        "Six fixed graphs, 100 class-stratified splits per graph and six training budgets. Every comparison of label policies uses identical test nodes, training counts and class quotas. The 15 arrival protocols are crossed with every budget and policy. Class labels are used to construct the retrospective sampling masks. The models use training labels for fitting and propagation, validation labels for selection, and test labels for scoring only.",
        f"At 30% random training labels and full visibility, the mean C&S gain over its own MLP ranged from {random_gains.min():+.2f} points on {random_gains.idxmin()} to {random_gains.max():+.2f} on {random_gains.idxmax()}. The lowest random-label budgets supported under the one-point accuracy margin were {frontier}. These are percentages of the existing nodes and apply to the full-batch, all-edges condition.",
        f"The proposal’s connectivity hypothesis is supported in specific settings. For example, on Rice31 the feature-only MLP predicts graduation year from academic majors at {100*primary.loc[('Rice31','random',30)].accuracy_mean-random_gains['Rice31']:.2f}% accuracy. Adding the friendship graph and training labels brings this to {100*primary.loc[('Rice31','random',30)].accuracy_mean:.2f}%. That large gain is relative to this weak feature baseline. On Roman Empire the validated MLP already supplies the final predictions at this budget. The hypothesis that balancing degree coverage improves **overall arrival accuracy** received no multiplicity-adjusted support in the primary comparisons. The subgroup results address a separate question about which arrivals were helped or harmed.",
        "## How much labeling buys good accuracy?",
        "The table gives C&S arrival accuracy (%) with random training labels, all arrivals together and all edges visible. Each entry is mean ± split SD over 100 splits. The final column gives the paired accuracy gain over the same MLP at 30% labels with its 95% Monte Carlo interval in percentage points. The [split variability table](results/split_variability.csv) also reports the observed 5th and 95th percentiles and the Monte Carlo uncertainty in the mean.",
        table(["Dataset",*[f"{b}% labels" for b in bs],"30% C&S − MLP [95% CI]"],
            [[d,*[f"{100*primary.loc[(d,'random',b)].accuracy_mean:.2f} ± {100*primary.loc[(d,'random',b)].accuracy_sd:.2f}" for b in bs],
              "{gain_pp_mean:+.2f} [{gain_pp_ci_low:+.2f}, {gain_pp_ci_high:+.2f}]".format(**primary.loc[(d,"random",30)])] for d in ds]),
        "Budgets are percentages of existing nodes. Class-proportional random sampling at 30% training plus 10% existing validation uses labels for about 32% of the original graph. Test labels on both cohorts are needed to conduct the benchmark. The three class-controlled policies additionally assume access to classes when designing masks.",
        "![Budget curves](results/figures/budget.png)",
        "We defined a loss of at most **one percentage point** relative to 60% with the same policy as acceptable. Below is the lowest tested budget for which that budget and every higher one cleared the simultaneous one-sided lower bound. A value of 60% means no lower qualifying sequence was established. The bounds account for 90 comparisons. An application with an absolute minimum accuracy should also check the accuracy levels above. See [all paired budget differences](results/budget_vs_60.csv).",
        table(["Dataset","Random","Degree weighted","Degree coverage"],[[d,*[str(front(d,p))+"%" for p in policies]] for d in ds]),
        f"For example, going from 60% to 50% on Cora cost {abs(savings.loc[('Cora','random',50)].difference_pp_mean):.2f} points on average. The simultaneous bound allows a loss of {abs(savings.loc[('Cora','random',50)].simultaneous_lower_pp):.2f} points. That uncertainty explains the 60% entry. An absolute target gives a different answer: Amazon Photo already averaged {100*primary.loc[('AmazonPhoto','random',10)].accuracy_mean:.2f}% at 10% labels.",
        "### How do the budgets change with a one-SD margin?",
        "In this post-hoc sensitivity analysis, a lower budget qualifies on its mean when its arrival accuracy is at least the 60% mean minus one split-to-split standard deviation. Each policy has its own 60% reference on each graph. Both quantities come from the same 100 splits. Only losses matter, so any improvement also qualifies.",
        "Each policy cell gives two percentages. The first is the lowest budget that qualifies on the observed means. The second is the lowest budget supported after allowing for uncertainty in the paired mean difference and in the reference SD. Both require every higher tested budget to qualify. A supported value of 60% means the comparisons did not establish a lower budget under this rule.",
        table(["Dataset","60% random mean ± SD (%)","Random (mean / supported)","Degree weighted (mean / supported)","Degree coverage (mean / supported)"],
              [[d,f"{one_sd.loc[(d,'random',50)].reference_mean_pct:.2f} ± {one_sd.loc[(d,'random',50)].reference_sd_pp:.2f}",
                *[sd_budgets(d,p) for p in policies]] for d in ds]),
        f"On Cora, the random-policy cutoff was {one_sd.loc[('Cora','random',50)].accuracy_floor_pct:.2f}%. At 50% labels, the observed mean was {one_sd.loc[('Cora','random',50)].mean_accuracy_pct:.2f}%. That clears the cutoff by {one_sd.loc[('Cora','random',50)].mean_above_floor_pp:.2f} points. The uncertainty-adjusted lower bound on that excess was {one_sd.loc[('Cora','random',50)].simultaneous_lower_above_floor_pp:+.2f} points, which explains why the supported entry is 60%.",
        f"A direct substitution of the observed SD for the one-point margin in the original calculation treats the SD as fixed. On Cora at 50% random labels that gives a lower bound of {one_sd.loc[('Cora','random',50)].lower_above_floor_if_sd_fixed_pp:+.2f} points above the floor. Accounting for uncertainty in the SD matters for this borderline decision. The CSV includes both bounds.",
        f"On Rice31, degree-weighted placement at 60% had a lower mean and a larger SD than random placement. Its one-SD floor was {one_sd.loc[('Rice31','degree_weighted',50)].accuracy_floor_pct:.2f}%, compared with {one_sd.loc[('Rice31','random',50)].accuracy_floor_pct:.2f}% for random. A policy can therefore qualify against its own reference at a smaller budget while delivering lower absolute accuracy. The direct placement comparisons below use a common test cohort at equal budgets.",
        "The supported budgets use approximate one-sided 95% simultaneous lower bounds across 90 comparisons. Leaving out one paired split at a time lets the estimated margin and the accuracy difference vary together. The original one-point rule measures an absolute loss. The one-SD rule measures loss relative to variability on this benchmark. [All one-SD cutoffs and paired bounds](results/budget_vs_60_one_sd.csv) · [Statistical design](DESIGN.md#one-sd-sensitivity-analysis).",
        "The [budgets under partial and missing connectivity](results/figures/budget_and_edges.png) show how the label curves change when arrivals have less graph information. Each line uses identical targets. Macro-F1, accuracy, split standard deviations and intervals for arriving and existing nodes are in the [performance table](results/performance.csv).",
        "At the 30% random budget, the same inference run also scored a fixed set of existing test nodes. Below, each arrival degree group uses cutoffs fitted on the existing graph and the arrival’s degree in the observed episode. Percentages are mean accuracies across splits with eligible nodes. Repeated degree cutoffs can leave a group empty.",
        table(['Dataset','Existing test (%)','Arrivals (%)','Arrival Q1 (%)','Q2 (%)','Q3 (%)','Q4 (%)'],[[d,txt(100*existing.loc[d].accuracy_mean),txt(100*primary.loc[(d,'random',30)].accuracy_mean),*[txt(100*bands.loc[(d,f'degree_q{q}')].cs_mean) for q in range(1,5)]] for d in ds]),
        "## Does degree-based placement help?",
        "Mean paired differences from random labels at the same 30% training count are in percentage points. Intervals are ordinary paired 95% intervals. Holm-adjusted tests in the full [placement table](results/placement_effects.csv) cover all 72 primary policy comparisons.",
        table(["Dataset","Degree weighted − random [95% CI]","Coverage − random [95% CI]"],[[d,delta(place.loc[(d,"degree_weighted",30)]),delta(place.loc[(d,"degree_coverage",30)])] for d in ds]),
        f"Of 72 comparisons over all budgets, {int((sig.difference_pp_mean>0).sum())} favored degree-based placement and {int((sig.difference_pp_mean<0).sum())} favored random placement after Holm adjustment. {len(meaningful)} adjusted differences had a mean magnitude of at least one point. "+" ".join(examples)+" These extremes summarize the evaluated grid. The headline comparison was defined on all arrivals and all edges.",
        "Weighted selection favors higher existing degree at every within-class draw. Coverage instead balances counts across the existing graph’s degree bands within each class until capacity runs out. A discrete degree distribution can produce empty bands. The [degree sampling measurements](results/selection_degrees.csv) quantify how far the policies actually moved the selected degrees. [Degree-stratified accuracy and denominators](results/subgroup_accuracy.csv) show who gained or lost.",
        "The [paired policy differences within arrival degree groups](results/degree_group_effects.csv) use the same held-out nodes in each comparison and report each group’s sample size. These exploratory intervals help distinguish subgroup changes from changes in overall accuracy.",
        f"On Amazon Photo at the 30% budget, favoring higher-degree training nodes moved the lowest-degree arrivals’ accuracy by {placement_bands.loc[('AmazonPhoto',30,'degree_weighted','degree_q1')].cs_difference_pp:+.2f} points relative to random placement, while the highest-degree arrivals changed by {placement_bands.loc[('AmazonPhoto',30,'degree_weighted','degree_q4')].cs_difference_pp:+.2f} points. The small overall change hides the larger loss in the least-connected group.",
        "Placement changes both which examples train the MLP and which nodes supply residuals and labels to C&S. The paired policy differences include both paths. The [within-protocol comparison](results/conditional_effects.csv) separates the change in MLP accuracy from the change in the additional C&S gain, without claiming those components are independent causal effects.",
        "![Placement effects](results/figures/placement.png)",
        "## How does arrival connectivity change the result?",
        "These comparisons use random 30% training labels and the same 32 test arrivals per split. Rows compare mean C&S accuracy (%) in independent reset-to-existing episodes. In the last column, a positive paired difference favors the full batch over batches of 16 at 25% cross-edge visibility, allowing peer edges in both. Other conditions are in the [paired protocol table](results/protocol_contrasts.csv).",
        table(["Dataset","Isolated","All, peer edges only","One, 25% cross","16, 25% cross + peers","All, 25% cross + peers","All − 16 [95% CI]"],
            [[d,*[txt(100*matched.loc[(d,size,r,p)].accuracy_mean) for size,r,p in [(1,0,0),(0,0,1),(1,.25,0),(16,.25,1),(0,.25,1)]],
                delta(protocol.query("dataset==@d and contrast=='full_minus_16' and retention==.25 and peers==1").iloc[0])] for d in ds]),
        "With both edge types absent the raw MLP supplies the top class. With peer edges only, no training residual reaches the batch, but smoothing can combine the peers’ feature scores. Cross edges allow paths to labeled existing nodes. Episodes simulate arrivals on all six fixed graph snapshots. A matched-panel estimate answers a different question from accuracy on every arrival, especially for the 18-class Roman Empire panel.",
        f"On Cora, switching on only peer edges at zero cross connectivity changed full-batch accuracy by {peer_only['Cora']:+.2f} points on the common panel. On Roman Empire the corresponding change was {peer_only['RomanEmpire']:+.2f}. These estimates refer to the same observation rule and target-node sample in each graph.",
        f"On Roman Empire at the 30% budget, existing-node validation selected zero correction and zero smoothing in {roman_zero} of 100 splits. In those splits C&S has the same arrival decisions as its MLP in every protocol. This directly explains a small or absent C&S gain there without attributing it solely to that graph's global homophily. [Selected propagation strengths](results/propagation_choices.csv).",
        "The [conditional effects](results/conditional_effects.csv) give paired policy and budget comparisons for every protocol and cohort. The [interactions](results/effect_interactions.csv) compare how those differences change with edge visibility or label budget. Their intervals are exploratory.",
        "![Arrival protocols](results/figures/arrival_protocols.png)",
        "## Where does homophily matter?",
        "These descriptive results use random 30% training labels, all arrivals together, 25% cross-edge retention and peer edges present. Edge homophily is the fraction of observed edges joining equal classes. Before and after refer to the whole visible graph. The existing–existing edge block is preserved exactly. The last two columns correlate node homophily with a 0/1 C&S error among held-out nodes, first within each split and then averaged over splits.",
        table(["Dataset","Existing graph h","Expanded graph h","Old–new h","New–new h","Arrival ρ(h,error)","Existing-test ρ(h,error)"],
             [[d,*[txt(structure.loc[d,k],".4f") for k in ["old_h_mean","graph_h_after_mean","cross_h_mean","peer_h_mean"]],
               *[txt(correlations.loc[(d,cohort),"rho_h_error_mean"],"+.3f") for cohort in ["arriving_all","existing_test"]]] for d in ds]),
        "Negative ρ means nodes with more same-class neighbors tended to make fewer errors. Isolates have undefined node homophily and are counted separately. Ground-truth classes enter these measurements only during evaluation. The [within-degree correlations](results/node_error_correlations.csv) also compare homophily with the MLP’s errors and the paired gain. These associations do not establish what would happen if a single edge or a node's class were changed. Random, class-blind edge thinning can leave global homophily almost unchanged while changing which individual nodes have usable neighbors.",
        f"The largest absolute mean change in whole-graph homophily in this setting was {100*structure.graph_h_change_mean.abs().max():.3f} percentage points. Local homophily–error correlations ranged from {hom.min():+.3f} on {hom.idxmin()} to {hom.max():+.3f} on {hom.idxmax()}. A global class-agreement rate alone is insufficient to tell where the errors occurred.",
        "![Local homophily and error](results/figures/local_homophily.png)",
        "Within communities, the table compares internal and boundary class agreement and gives the community-level Spearman correlation between internal homophily and arrival error. Louvain uses the existing topology, with arrival membership assigned from old neighbors. Rice additionally uses recorded residential affiliation, withheld from the predictor. Correlations use groups with at least five test arrivals and defined internal homophily. Community counts and unassigned arrivals vary by split.",
        table(["Dataset / groups","Eligible groups per split","Internal h","Boundary h","Mean community ρ(h,error)"],
            [[f"{d} / {g}",txt(cs.loc[(d,g),"eligible_mean"],".1f"),txt(edge.loc[(d,g),"internal_h_mean"],".3f"),
              txt(edge.loc[(d,g),"boundary_h_mean"],".3f"),txt(cs.loc[(d,g),"rho_internal_h_error_mean"],"+.3f")] for d in ds for g in (["louvain","observed"] if d=="Rice31" else ["louvain"])]),
        "Internal and boundary fractions pool edge endpoint counts across eligible groups within a split. A boundary edge leads outside the group, including to an endpoint whose residence or Louvain assignment is unknown. An edge between two eligible groups contributes to both boundary counts. On Rice the detected-community and recorded-residence correlations differ, so the community definition matters when interpreting the association. [Community denominators and coverage](results/community_summary.csv) · [Community edge statistics and Rice residences](results/community_edges.csv) · [Graph and existing-node homophily change](results/graph_homophily.csv).",
        "![Detected communities and observed groups at Rice](results/figures/community_homophily.png)",
        "## Reproduction and limits",
        "The [100-split transductive reference](BASE_REFERENCE.md) tests Cora and PubMed on the same arrival cohort using raw plus spectral coordinates and a 60%-of-whole-graph training set. This regime uses additional labels and topology during preprocessing. Differences versus the arriving-node study combine those changes. At fixed raw model, labels, coefficients and fully restored adjacency, the same C&S operator gives the same predictions irrespective of the name given to the split.",
        "All uncertainty intervals in this report concern random splits/training on each fixed graph. They do not estimate variability across independently sampled networks, annotation noise, selectively missing real-world edges, or time. Label quotas give a fair retrospective comparison while limiting operational claims about choosing annotations whose classes are still unknown. Increasing the number of splits improves precision for this benchmark without resolving those design limitations."]
    lines.extend(["## What was saved and verified?",
        "The six dataset databases and one base-reference database keep the split-level metrics and 110 representative checkpoints. Every mask can be reconstructed from its graph and seed and checked against its stored fingerprint. One trained model serves all 15 arrival protocols. The temporary raw-score queue was removed after verification. [Run and checkpoint audit](results/audit.json) · [Published-table audit](results/report_audit.json) · [Class counts](results/class_counts.csv) · [Storage](results/storage.json)."])
    if (output/'cpu_timing.json').exists() and (output/'training_time.csv').exists():
        cpu=pd.read_json(output/'cpu_timing.json').set_index('dataset')
        gpu=read('training_time').query('budget==30').set_index('dataset')
        lines.extend(["These timings cover fitting the three independent policy MLPs together for a 30% budget, including validation and producing raw predictions. CPU times use one split on two threads. GPU times are medians over 100 splits on the study’s RTX 2080 Ti hardware. A CPU can run a small experiment. The complete study benefits from GPU batching. Propagation and analysis have separate runtimes. [Evaluation timing](results/evaluation_time.json).",
            table(['Dataset','CPU seconds / 3 fits (one split)','GPU seconds / 3 fits (median)'],[[d,txt(cpu.loc[d].elapsed_seconds),txt(gpu.loc[d].train_three_policies_median_seconds)] for d in ds])])
    (output.parent/"FINDINGS.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="Directory of aggregate CSV tables")
    make(parser.parse_args().output)
