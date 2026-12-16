"""Paired tests for the availability experiment on the archived split panel."""
import numpy as np
import pandas as pd
from scipy.stats import t

from .data import DATASETS
from .availability import BUDGETS, CONTACT, POLICIES


SEEDS = range(4000, 4100)


def paired_stats(effects):
    """Differences on the original scale, CI and one-sided p for a positive mean."""
    x = np.asarray(effects, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected at least two finite paired split differences")
    n = len(x)
    mean = x.mean()
    sd = x.std(ddof=1)
    se = sd / np.sqrt(n)
    half = t.ppf(.975, n - 1) * se
    if se == 0:
        p = 0.0 if mean > 0 else 1.0
        p_two = 0.0 if mean != 0 else 1.0
    else:
        p = t.sf(mean / se, n - 1)
        p_two = 2 * t.sf(abs(mean / se), n - 1)
    return dict(mean_pp=mean, sd_pp=sd, low_pp=mean-half, high_pp=mean+half,
                p_positive=p, p_two_sided=p_two)


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid family of test probabilities")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def availability_summaries(frame):
    metrics = []
    tests = []
    purchases = []
    for (name, budget), group in frame.groupby(["dataset", "budget"], sort=False):
        keys = dict(dataset=name, budget=budget)
        acc = group.pivot(index="seed", columns=["contact", "policy"], values="arrival_cs_accuracy") * 100
        raw = group.pivot(index="seed", columns=["contact", "policy"], values="arrival_mlp_accuracy") * 100
        for (contact, policy), arm in group.groupby(["contact","policy"], sort=False):
            metrics.append(dict(**keys, contact=contact, policy=policy, splits=len(arm),
                                arrival_accuracy_pct=100*arm.arrival_cs_accuracy.mean(),
                                accuracy_sd_pp=100*arm.arrival_cs_accuracy.std(),
                                arrival_macro_f1=arm.arrival_cs_macro_f1.mean(),
                                mlp_accuracy_pct=100*arm.arrival_mlp_accuracy.mean(),
                                mean_contact_percentile=100*arm.pool_rank.mean(),
                                mean_purchase_percentile=100*arm.train_rank.mean(),
                                pct_arrivals_touching_label=100*arm.arrival_seed_neighbor_fraction.mean(),
                                splits_missing_classes=(arm.missing_classes>0).sum()))
            if policy != "random":
                diff = acc[contact,policy] - acc[contact,"random"]
                raw_diff = raw[contact,policy] - raw[contact,"random"]
                purchases.append(dict(**keys,contact=contact,policy=policy,**paired_stats(diff),
                                      mlp_change_pp=raw_diff.mean(),
                                      cs_increment_change_pp=(diff - raw_diff).mean()))
        neutral_gain = acc["neutral","degree_coverage"] - acc["neutral","random"]
        for bias in ("low","high"):
            harm = acc["neutral","random"] - acc[bias,"random"]
            benefit = acc[bias,"degree_coverage"] - acc[bias,"random"]
            terms = {label:paired_stats(values) for label,values in (
                ("deficit",harm), ("benefit",benefit), ("interaction",benefit-neutral_gain))}
            row = dict(**keys, contact=bias, splits=len(acc),
                       joint_p=max(part["p_positive"] for part in terms.values()))
            for label, part in terms.items():
                row.update({f"{label}_{k}":v for k,v in part.items()})
            tests.append(row)
    claims = pd.DataFrame(tests)
    claims["repair_p_holm_24"] = holm(claims.joint_p)
    claims["deficit_two_sided_p_holm_24"] = holm(claims.deficit_p_two_sided)
    comparisons = pd.DataFrame(purchases)
    comparisons["two_sided_p_holm_72"] = holm(comparisons.p_two_sided)
    return pd.DataFrame(metrics), claims, comparisons


def plot_availability(claims, output):
    """Show the size of the induced deficit alongside the size of the attempted repair."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    datasets = ["Cora", "PubMed", "Amazon Photo", "Roman Empire", "Amazon Ratings", "Rice31"]
    positions = np.arange(len(datasets))
    fig, axes = plt.subplots(2, 2, figsize=(10.1, 6.9), sharex=True, sharey=True)
    styles = (("low", "Low-degree contact", "#147a7e", "o", -.14),
              ("high", "High-degree contact", "#954a1b", "s", .14))
    for row, budget in enumerate((10,30)):
        for col, (term,title) in enumerate((("deficit","Cost of biased access"),
                                            ("benefit","Gain from degree coverage inside the pool"))):
            ax = axes[row,col]
            for bias,label,color,marker,offset in styles:
                part = claims.loc[(claims.contact == bias) & (claims.budget == budget)].set_index("dataset").loc[list(DATASETS)]
                m = part[f"{term}_mean_pp"].to_numpy()
                err = np.array([m - part[f"{term}_low_pp"], part[f"{term}_high_pp"] - m])
                ax.errorbar(m, positions + offset, xerr=err, fmt=marker, color=color, ms=4.5,
                            lw=1.15, capsize=2, label=label)
            ax.axvline(0, color="#545454", lw=.8)
            ax.set_yticks(positions, datasets)
            ax.set_ylim(len(positions)-.55, -.55)
            ax.set_title(f"{title}\n{budget}% training labels", fontsize=10)
            ax.grid(axis="x", alpha=.18)
            ax.spines[["top","right"]].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.supxlabel("Change in arrival accuracy (percentage points), with paired 95% intervals", fontsize=10)
    fig.tight_layout(rect=(0,.035,1,.945))
    dest = output / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "label_availability.png", dpi=165, bbox_inches="tight")
    plt.close(fig)
