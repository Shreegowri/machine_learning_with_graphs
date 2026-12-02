"""Post-hoc paired estimates for peer-edge interactions and attainable placement gains."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import t

from .storage import CFG, OUT, unpack


RETENTIONS = (0.0, 0.25, 1.0)
ALPHA = 0.05


def peer_interactions(output):
    """How does the accuracy gain from peer edges change with cross-edge visibility?"""
    rows = []
    family_size = len(CFG["datasets"]) * (len(RETENTIONS) - 1)
    seeds = list(range(CFG["first_seed"], CFG["first_seed"] + CFG["splits"]))
    required = {(r, peers) for r in RETENTIONS for peers in (0, 1)}
    critical = t.ppf(1 - ALPHA / (2 * family_size), len(seeds) - 1)
    for dataset in CFG["datasets"]:
        path = output / f"{dataset}.sqlite"
        paired = []
        seen = []
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for seed, blob in db.execute("SELECT seed, result FROM crossed ORDER BY seed"):
                arms = [row for row in unpack(blob)["scores"]
                        if row["budget"] == 30 and row["policy"] == "random"
                        and row["method"] == "cs" and row["batch_size"] == 0
                        and row["cohort"] == "arriving_all"]
                scores = {(row["retention"], row["peers"]): row["accuracy"] for row in arms}
                if (len(arms) != len(required) or scores.keys() != required
                        or len({row["n"] for row in arms}) != 1):
                    raise ValueError(f"Incomplete paired arrival cohorts for {dataset}, seed {seed}")
                seen.append(seed)
                paired.append([100 * (scores[r, 1] - scores[r, 0]) for r in RETENTIONS])
        gains = np.asarray(paired)
        if seen != seeds or not np.isfinite(gains).all():
            raise ValueError(f"Expected all configured splits and finite accuracies for {dataset}")
        for j, (start, end) in enumerate(zip(RETENTIONS, RETENTIONS[1:])):
            change = gains[:, j + 1] - gains[:, j]
            mean = change.mean()
            sd = change.std(ddof=1)
            half = critical * sd / np.sqrt(len(seeds))
            rows.append(dict(dataset=dataset, budget=30, policy="random", batch_size=0,
                             cohort="arriving_all", retention_from=start, retention_to=end,
                             peer_gain_from_pp=gains[:, j].mean(), peer_gain_to_pp=gains[:, j + 1].mean(),
                             change_pp=mean, change_sd_pp=sd, paired_splits=len(seeds),
                             family_size=family_size, simultaneous_lower_pp=mean - half,
                             simultaneous_upper_pp=mean + half))
    return pd.DataFrame(rows)


def placement_bounds(output):
    """Bound each placement's mean advantage over class-stratified random selection."""
    keys = ["dataset", "budget", "policy"]
    cols = [*keys, "difference_pp_mean", "difference_pp_sd", "difference_pp_splits"]
    placement = pd.read_csv(output / "placement_effects.csv", usecols=cols)
    wanted = {(d, b, p) for d in CFG["datasets"] for b in CFG["budgets"]
              for p in CFG["policies"] if p != "random"}
    if (set(placement[keys].itertuples(index=False, name=None)) != wanted
            or len(placement) != len(wanted)
            or not placement.difference_pp_splits.eq(CFG["splits"]).all()
            or not np.isfinite(placement[["difference_pp_mean", "difference_pp_sd"]]).all().all()):
        raise ValueError("Expected every dataset, budget and degree-policy comparison across all splits")
    n = placement.difference_pp_splits
    critical = t.ppf(1 - ALPHA / len(wanted), n - 1)
    placement["family_size"] = len(wanted)
    placement["simultaneous_upper_pp"] = placement.difference_pp_mean + critical * placement.difference_pp_sd / np.sqrt(n)
    placement["rules_out_one_point_gain"] = placement.simultaneous_upper_pp < 1.0
    return placement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT,
                        help="Directory containing crossed databases and placement_effects.csv; writes both estimates here")
    output = parser.parse_args().output
    peers = peer_interactions(output)
    placement = placement_bounds(output)
    for frame, filename in ((peers, "peer_edge_interaction.csv"), (placement, "placement_gain_bounds.csv")):
        frame.to_csv(output / filename, index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
