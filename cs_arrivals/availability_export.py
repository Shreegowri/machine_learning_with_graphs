"""Verify complete paired availability runs and export their compact seed table."""
import argparse
from contextlib import closing
import csv
import gzip
import io
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from .availability import acquisitions, BUDGETS, CONTACT, DEST, POLICIES
from .data import build_split, DATASETS, load_graph
from .fit import ids_hash
from .storage import CFG, OUT, unpack


def read_only(path):
    return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True))


def repeat_audit(folder, repeated):
    checks = {}
    for path in sorted(repeated.glob("*.sqlite")):
        with read_only(folder/path.name) as saved, read_only(path) as new:
            pairs = []
            for seed,budget,blob in new.execute("SELECT seed,budget,result FROM splits ORDER BY seed,budget"):
                original = saved.execute("SELECT result FROM splits WHERE seed=? AND budget=?",(seed,budget)).fetchone()
                if original is None:
                    raise ValueError("Repeat does not match a primary split")
                outcomes = [unpack(x) for x in (original[0],blob)]
                for observation in outcomes:
                    for row in observation["rows"]:
                        row.pop("training_seconds")
                if outcomes[0] != outcomes[1]:
                    raise ValueError(f"Repeat outcomes differ on {path.stem}/{seed}/{budget}")
                pairs.append([seed,budget])
            if pairs:
                checks[path.stem] = pairs
    if not checks:
        raise ValueError("No repeated fits to verify")
    return checks


def export(folder, repeated=None):
    records, overview = [], {}
    expected_seeds = set(range(CFG["first_seed"],CFG["first_seed"]+CFG["splits"]))
    expected_arms = {(c,p) for c in CONTACT for p in POLICIES}
    for ds in DATASETS:
        graph = load_graph(ds)
        min_by_class = np.full(graph.classes, graph.n, dtype=int)
        sizes, occupied_bands, lost = set(), set(), 0
        rank_changes = {"low_minus_neutral": [], "high_minus_neutral": []}
        with read_only(folder/(ds+".sqlite")) as data, read_only(OUT/(ds+".sqlite")) as archive:
            keys = set(data.execute("SELECT seed,budget FROM splits"))
            if keys != {(s,b) for s in expected_seeds for b in BUDGETS}:
                raise ValueError(f"Incomplete or unexpected split/budget combinations on {ds}")
            for seed in sorted(expected_seeds):
                split = build_split(graph,seed)
                degree = np.diff(graph.adjacency[split.old][:,split.old].indptr)
                candidates = np.bincount(graph.y[split.candidates],minlength=graph.classes)
                candidate_mix = candidates / candidates.sum()
                previous = unpack(archive.execute(
                    "SELECT metadata FROM fits WHERE seed=? AND budget=10 AND policy='random'",(seed,)
                ).fetchone()[0])
                for budget, blob in data.execute("SELECT budget,result FROM splits WHERE seed=? ORDER BY budget",(seed,)):
                    item = unpack(blob)
                    for name in ("arrival","validation","test"):
                        observed = ids_hash(getattr(split,name))
                        if observed != previous[f"{name}_hash"] or item[f"{name}_hash"] != observed:
                            raise ValueError(f"Unmatched {name} cohort in {ds}/{seed}")
                    observed_arms = {(r["contact"],r["policy"]):r for r in item["rows"]}
                    if set(observed_arms) != expected_arms or len(item["rows"]) != len(expected_arms):
                        raise ValueError("Duplicate or missing policy arm")
                    neutral_rank = observed_arms["neutral","random"]["pool_rank"]
                    for contact in ("low","high"):
                        rank_changes[contact+"_minus_neutral"].append(
                            observed_arms[contact,"random"]["pool_rank"] - neutral_rank)
                    for arm in acquisitions(split.old, split.candidates, degree, split.degree_cutoffs, seed, budget):
                        row = observed_arms[arm["contact"],arm["policy"]]
                        pool, ids = arm["pool"], arm["train"]
                        if (row["pool_hash"] != ids_hash(pool) or row["train_hash"] != ids_hash(ids)
                            or len(np.unique(ids)) != row["train_n"] or len(pool) != 2*len(ids)
                            or not np.isin(ids,pool).all() or not np.isin(pool,split.candidates).all()):
                            raise ValueError("Contact or purchase mask failed its reproducibility audit")
                        actual = np.bincount(graph.y[ids],minlength=graph.classes)
                        contacted = np.bincount(graph.y[pool],minlength=graph.classes)
                        min_by_class = np.minimum(min_by_class,actual)
                        lost += int(np.any(actual == 0))
                        occupied_bands.add(int(np.count_nonzero(row["pool_bands"])))
                        np.testing.assert_array_equal(row["class_counts"],actual)
                        # The MLP helper stores the true number of fitted parameters.
                        # Its input and hidden widths are fixed, so this identifies
                        # the softmax output width independently of the metrics.
                        h = CFG["hidden"]
                        non_output = (graph.x.shape[1]+1)*h + (h+1)*h + 4*h
                        output_dim, rem = divmod(row["parameters"]-non_output,h+1)
                        if rem or output_dim != graph.classes:
                            raise ValueError("Fit did not retain the full class vocabulary")
                        sizes.add(output_dim)
                        for metric in ("accuracy","macro_f1"):
                            for role in ("arrival","existing"):
                                for model in ("mlp","cs"):
                                    if not 0 <= row[f"{role}_{model}_{metric}"] <= 1:
                                        raise ValueError("Invalid evaluation metric")
                        records.append(dict(dataset=ds,seed=seed,budget=budget,
                                            pool_class_tv=float(abs(contacted/len(pool)-candidate_mix).sum()/2),
                                            train_class_tv=float(abs(actual/len(ids)-candidate_mix).sum()/2),
                                            **row))
        overview[ds] = dict(splits=len(expected_seeds), fits=len(expected_seeds)*len(BUDGETS)*len(expected_arms),
                            verified_output_width=next(iter(sizes)), fits_missing_any_class=lost,
                            minimum_training_counts_by_class=min_by_class.tolist(),
                            distinct_numbers_of_occupied_contact_bands=sorted(occupied_bands),
                            range_of_contact_rank_changes={k:[min(v),max(v)] for k,v in rank_changes.items()})
    target = folder/"availability_splits.csv.gz"
    temp = target.with_suffix(".tmp")
    with temp.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb",mtime=0) as zipped, \
            io.TextIOWrapper(zipped,encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            writer.writerow({k:json.dumps(v,separators=(",",":")) if isinstance(v,list) else v
                             for k,v in record.items()})
    os.replace(temp,target)
    details = dict(verified_fits=len(records),datasets=overview)
    if repeated is not None:
        details["exact_repeat_checks_except_runtime"] = repeat_audit(folder,repeated)
    (folder/"availability_audit.json").write_text(json.dumps(details,indent=2)+"\n",encoding="utf-8")
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEST)
    parser.add_argument("--repeat",type=Path,help="Optional second run to compare against the primary results")
    args = parser.parse_args()
    print(json.dumps(export(args.output,args.repeat),indent=2))


if __name__ == "__main__":
    main()
