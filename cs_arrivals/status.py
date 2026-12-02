"""Read-only progress, also usable after results are compacted."""
import sqlite3
from .storage import CFG, OUT


def status(output=OUT):
    rows=[]
    for dataset in CFG["datasets"]:
        path=output/f"{dataset}.sqlite"
        counts=dict(fitted=0,evaluated=0,crossed=0)
        if path.exists():
            with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=30) as db:
                tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                for field,name in [("fitted","fits"),("evaluated","evaluated"),("crossed","crossed")]:
                    if name in tables: counts[field]=db.execute("SELECT count(*) FROM "+name).fetchone()[0]
        rows.append(dict(dataset=dataset,**counts))
    return rows


if __name__=="__main__":
    for row in status():
        print("{dataset:15} {fitted:4} fits  {evaluated:3} detailed splits  {crossed:3} protocol splits".format(**row))
