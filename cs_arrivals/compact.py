"""Drop only temporary inference scores, after all requested results pass audit."""
import json
import sqlite3
from pathlib import Path
from .storage import CFG, OUT


def compact(output=OUT):
    check=json.loads((output/"audit.json").read_text())
    aggregates=json.loads((output/"report_audit.json").read_text())
    if check["status"]!="complete" or not aggregates["checks_total"]:
        raise RuntimeError("Complete the independent audits first")
    rows=[]
    history=output/'storage.json'
    original={r['dataset']:r['bytes_before_compaction'] for r in json.loads(history.read_text())} if history.exists() else {}
    for ds in CFG["datasets"]:
        path=output/f"{ds}.sqlite"
        db=sqlite3.connect(path,timeout=90)
        before=path.stat().st_size
        expected=set(range(CFG["first_seed"],CFG["first_seed"]+CFG["splits"]))
        for tab in ("evaluated","crossed"):
            found={r[0] for r in db.execute("SELECT seed FROM "+tab)}
            if found!=expected: raise ValueError(f"Incomplete {ds} {tab}")
        nfits=db.execute("SELECT count(*) FROM fits").fetchone()[0]
        states=db.execute("SELECT count(checkpoint) FROM fits").fetchone()[0]
        if nfits!=len(expected)*18 or states!=18: raise ValueError(f"Incomplete saved models in {ds}")
        with db: db.execute("DELETE FROM pending")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        db.execute("VACUUM")
        db.execute("PRAGMA journal_mode=DELETE")
        if db.execute("PRAGMA integrity_check").fetchone()!=("ok",): raise RuntimeError(f"Invalid {ds}")
        db.close()
        rows.append(dict(dataset=ds,fits=nfits,retained_checkpoints=states,bytes=path.stat().st_size,
                         bytes_before_compaction=original.get(ds,before)))
    with sqlite3.connect(output/'base.sqlite',timeout=90) as base:
        base.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        base.execute('PRAGMA journal_mode=DELETE')
        if base.execute('PRAGMA integrity_check').fetchone()!=('ok',): raise RuntimeError('Invalid base')
    base.close()
    for name in ('train0.log','train1.log','cross0.log','cross1.log','cross_cpu2.log'):
        file=output/name
        if file.exists() and not file.stat().st_size: file.unlink()
    for file in output.glob("*.err"):
        if not file.stat().st_size: file.unlink()
    history.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    compact(parser.parse_args().output)
