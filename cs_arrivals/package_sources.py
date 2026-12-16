"""Verify the study files or rebuild their checksum manifest."""
import argparse
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT/"reproducibility.json"


def record(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def inventory():
    sources = [PROJECT/name for name in (".gitattributes", ".gitignore", "pytest.ini", "requirements.txt",
               "requirements-lock.txt", "dataset_manifest.json", "environment.json", "cs_arrivals/config.json")]
    sources.extend(PROJECT.glob("*.md"))
    sources.append(PROJECT/"availability_extra/README.md")
    for folder in ("cs_arrivals", "correct_smooth", "tests"):
        sources.extend((PROJECT/folder).rglob("*.py"))
    sources.extend((PROJECT/"configs").glob("*.yaml"))
    sources.extend((PROJECT/"docs").glob("*.md"))
    sources.append(PROJECT/"docs/Node arrival study interpretation.docx")
    sources.extend([PROJECT/"references/base/REPORT.md", PROJECT/"references/base/summary.csv"])

    datasets = json.loads((PROJECT/"dataset_manifest.json").read_text(encoding="utf-8"))
    inputs = [PROJECT/"data/Rice31/Rice31.mat"]
    for name, item in datasets.items():
        inputs.extend(PROJECT/"data"/name/rel for rel in item.get("raw_files", {}))
    for name in ("Cora", "PubMed"):
        spectral, = (PROJECT/"data"/name).glob("spectral_*.npy")
        inputs.append(spectral)

    results = [p for p in (PROJECT/"results").iterdir() if p.is_file() and
               p.suffix in {".sqlite", ".json", ".csv", ".png"}]
    results.extend(p for p in (PROJECT/"availability_extra").iterdir()
                   if p.is_file() and p.suffix in {".csv", ".gz", ".json"})
    results.extend(p for p in (PROJECT/"results/figures").iterdir() if p.suffix in {".pdf", ".png"})
    return {group: {p.relative_to(PROJECT).as_posix(): record(p) for p in sorted(paths)}
            for group, paths in [("sources", sources), ("inputs", inputs), ("results", results)]}


def build():
    files = inventory()
    MANIFEST.write_text(json.dumps(files, indent=2)+"\n", encoding="utf-8")


def verify():
    expected = json.loads(MANIFEST.read_text(encoding="utf-8"))
    groups = inventory()
    for group, found in groups.items():
        old = expected[group]
        changed = [rel for rel in sorted(old.keys() | found.keys()) if old.get(rel) != found.get(rel)]
        if changed:
            raise ValueError(f"Release manifest differs for {group}: {', '.join(changed)}")
    print("Verified "+", ".join(f"{len(files)} {name}" for name, files in groups.items())+".")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check recorded file hashes without writing files")
    if not parser.parse_args().verify:
        build()
    verify()
