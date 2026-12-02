"""One SQLite database per graph. Raw probabilities are a temporary inter-stage queue."""
from pathlib import Path
import hashlib
import json
import sqlite3
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
OUT = HERE.parent / "results"


def jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def pack(obj):
    return zlib.compress(json.dumps(obj, separators=(",", ":"), default=jsonable).encode(), 3)


def unpack(blob):
    return json.loads(zlib.decompress(blob))


def source_signature(names):
    dig = hashlib.sha256()
    for name in sorted(names):
        dig.update(name.encode())
        dig.update((HERE / name).read_bytes())
    return dig.hexdigest()


def db_for(dataset, output=OUT):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(output / f"{dataset}.sqlite", timeout=120)
    db.execute("PRAGMA busy_timeout=120000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS manifest(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS fits(seed INT,budget INT,policy TEXT,metadata BLOB,checkpoint BLOB,
        PRIMARY KEY(seed,budget,policy));
    CREATE TABLE IF NOT EXISTS pending(seed INT,budget INT,policy TEXT,probs BLOB,
        PRIMARY KEY(seed,budget,policy));
    CREATE TABLE IF NOT EXISTS evaluated(seed INT PRIMARY KEY, result BLOB);
    """)
    return db


def lock_value(db, key, value):
    with db:
        db.execute("INSERT OR IGNORE INTO manifest VALUES (?,?)",(key,value))
        old = db.execute("SELECT value FROM manifest WHERE key=?",(key,)).fetchone()[0]
        if old != value:
            raise RuntimeError(f"{key} differs from this database; select a fresh --output directory")
