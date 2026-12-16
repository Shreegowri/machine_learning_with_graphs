"""Rebuild Appendix G from the published split table or from a new export."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .availability_analysis import (BUDGETS, CONTACT, DATASETS, POLICIES, SEEDS,
                                    availability_summaries, plot_availability)


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "availability_extra"
SPLITS = ARCHIVE / "availability_splits.csv.gz"
FIGURE = ROOT / "results" / "figures" / "label_availability.png"


def read_panel(path):
    data = pd.read_csv(path, float_precision="round_trip")
    keys = ["dataset", "seed", "budget", "contact", "policy"]
    expected = pd.MultiIndex.from_product([DATASETS, SEEDS, BUDGETS, list(CONTACT), POLICIES],
                                          names=keys)
    actual = pd.MultiIndex.from_frame(data[keys])
    if not actual.is_unique or len(expected.symmetric_difference(actual)):
        raise ValueError("Unexpected, duplicate or missing split rows")
    if not data.pool_n.eq(2 * data.train_n).all():
        raise ValueError("Unexpected pool sizes")
    if not data.groupby(keys[:-1]).pool_hash.nunique().eq(1).all():
        raise ValueError("Policies used different pools")
    if not data.missing_classes.eq(0).all():
        raise ValueError("A fit omitted a class")
    for field in ("arrival_cs_accuracy", "arrival_mlp_accuracy", "pool_class_tv", "train_class_tv"):
        if not data[field].between(0, 1).all():
            raise ValueError(f"Invalid values in {field}")
    return data


def check_masks(data):
    """Check every saved selection against the six raw graphs without training."""
    import numpy as np

    from .availability import acquisitions
    from .availability_export import read_only
    from .data import build_split, load_graph
    from .fit import ids_hash
    from .storage import OUT, unpack

    rows = {(r.dataset, r.seed, r.budget, r.contact, r.policy): r for r in data.itertuples()}
    for name in DATASETS:
        graph = load_graph(name)
        with read_only(OUT / f"{name}.sqlite") as db:
            for seed in SEEDS:
                split = build_split(graph, seed)
                saved = db.execute("SELECT metadata FROM fits WHERE seed=? AND budget=10 "
                                   "AND policy='random'", (seed,)).fetchone()
                if saved is None:
                    raise ValueError(f"Missing original split for {name}/{seed}")
                prior = unpack(saved[0])
                for role in ("arrival", "validation", "test"):
                    if ids_hash(getattr(split, role)) != prior[f"{role}_hash"]:
                        raise ValueError(f"Different {role} mask for {name}/{seed}")
                degree = np.diff(graph.adjacency[split.old][:, split.old].indptr)
                counts = np.bincount(graph.y[split.candidates], minlength=graph.classes)
                candidate_mix = counts / counts.sum()
                for budget in BUDGETS:
                    arms = acquisitions(split.old, split.candidates, degree, split.degree_cutoffs,
                                        seed, budget)
                    for arm in arms:
                        key = (name, seed, budget, arm["contact"], arm["policy"])
                        row = rows[key]
                        for role in ("pool", "train"):
                            ids = arm[role]
                            if (ids_hash(ids) != getattr(row, f"{role}_hash")
                                    or len(ids) != getattr(row, f"{role}_n")):
                                raise ValueError(f"Different {role} selection for {key}")
                            actual = np.bincount(graph.y[ids], minlength=graph.classes)
                            tv = abs(actual / len(ids) - candidate_mix).sum() / 2
                            if abs(tv - getattr(row, f"{role}_class_tv")) > 1e-12:
                                raise ValueError(f"Different {role} class mix for {key}")
                            if role == "train" and actual.tolist() != json.loads(row.class_counts):
                                raise ValueError(f"Different training counts for {key}")
        print(name, "verified split masks, contact pools, purchases and class shares", flush=True)


def table_17(repair):
    """Use the report's graph and column order. Units are percentage points."""
    index = repair.set_index(["dataset", "budget", "contact"])
    rows = []
    for name in ("Cora", "PubMed", "AmazonPhoto", "AmazonRatings", "RomanEmpire", "Rice31"):
        row = {"dataset": name}
        for budget in BUDGETS:
            for contact in ("low", "high"):
                estimates = index.loc[(name, budget, contact)]
                row[f"cost_{budget}_{contact}"] = estimates.deficit_mean_pp
                row[f"benefit_{budget}_{contact}"] = estimates.benefit_mean_pp
        rows.append(row)
    return pd.DataFrame(rows)


def findings(data, repair, purchases):
    """Counts are over contrasts. Roman Empire metrics are means over paired splits."""
    sig = purchases.two_sided_p_holm_72.le(.05)
    condition = (data.dataset == "RomanEmpire") & (data.budget == 10) & (data.contact == "high")
    subset = data.loc[condition & data.policy.isin(["random", "degree_coverage"])]
    tv = 100 * subset.groupby("policy").train_class_tv.mean()
    comparison = purchases.set_index(["dataset", "budget", "contact", "policy"]).loc[
        ("RomanEmpire", 10, "high", "degree_coverage")]
    cost = repair.set_index(["dataset", "budget", "contact"]).loc[
        ("RomanEmpire", 10, "high"), "deficit_mean_pp"]
    return {
        "fits": len(data),
        "fits_missing_classes": int(data.missing_classes.gt(0).sum()),
        "joint_repair": {"tested": len(repair), "supported": int(repair.repair_p_holm_24.le(.05).sum())},
        "purchases": {
            "tested": len(purchases),
            "uniform_favored": int((sig & purchases.mean_pp.lt(0)).sum()),
            "degree_rule_favored": int((sig & purchases.mean_pp.gt(0)).sum()),
            "inconclusive": int((~sig).sum()),
        },
        "roman_empire_10_high_contact": {
            "cost_pp": float(cost),
            "coverage_minus_uniform_pp": float(comparison.mean_pp),
            "mlp_change_pp": float(comparison.mlp_change_pp),
            "propagation_increment_change_pp": float(comparison.cs_increment_change_pp),
            "uniform_tv_pct": float(tv["random"]),
            "coverage_tv_pct": float(tv["degree_coverage"]),
            "uniform_and_coverage_fits": len(subset),
            "fits_with_both_strengths_zero": int(((subset.ac == 0) & (subset.asm == 0)).sum()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SPLITS, help="Split table from availability_export")
    parser.add_argument("--check-masks", action="store_true", help="Recreate selection hashes from the prepared graphs")
    args = parser.parse_args()
    published = args.input.resolve() == SPLITS.resolve()
    out = ROOT / "work" / ("availability_rebuilt" if published else "availability_refit_analysis")
    out.mkdir(exist_ok=True, parents=True)
    data = read_panel(args.input)
    if args.check_masks:
        check_masks(data)
    summary, repair, purchases = availability_summaries(data)
    for suffix, frame in (("summary", summary), ("repair", repair), ("purchases", purchases),
                          ("table_17", table_17(repair))):
        path = out / f"availability_{suffix}.csv"
        frame.to_csv(path, index=False, float_format="%+.2f" if suffix == "table_17" else "%.10g")
        if published:
            pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(ARCHIVE / path.name),
                                          check_dtype=False, rtol=1e-8, atol=1e-12)
            print(path.name, len(frame), "rows verified")
    result = findings(data, repair, purchases)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    (out / "findings.json").write_text(report + "\n", encoding="utf-8")
    plot_availability(repair, out)
    if published:
        figure = out / "figures" / FIGURE.name
        print("Figure 8 matches the published PNG" if figure.read_bytes() == FIGURE.read_bytes()
              else "PNG bytes differ. Rendering varies with fonts and plotting libraries.")
    print("Output directory", out)


if __name__ == "__main__":
    main()
