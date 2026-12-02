"""Verify the bundled graph inputs and build the local PyG caches once."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .data import DATASETS, ROOT, load_graph
from .graph_support.data import _load_pyg_dataset
from .graph_support.selection_diagnostics import load_cached_graph


PROJECT = ROOT.parent
RAW_SOURCES = {
    "Cora": "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/",
    "PubMed": "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/",
    "AmazonPhoto": "https://raw.githubusercontent.com/shchur/gnn-benchmark/master/data/npz/",
    "RomanEmpire": "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data/",
    "AmazonRatings": "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data/",
}


def verify_file(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Input checksum mismatch: {path}")


def input_file(path, sha256, url, fetch_missing):
    if not path.exists() and fetch_missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            download = Path(tmp) / path.name
            with urlopen(url, timeout=90) as response, download.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            verify_file(download, sha256)
            download.replace(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Restore it from Git or use --fetch-missing.")
    verify_file(path, sha256)
    return path


def prepare_bundled(name, fetch_missing=False):
    manifest = json.loads((PROJECT/"dataset_manifest.json").read_text(encoding="utf-8"))
    spec = manifest[name]
    directory = PROJECT/"data"/name
    if name == "Rice31":
        input_file(directory/"Rice31.mat", spec["sha256"], spec["source_url"], fetch_missing)
        graph = load_graph(name)
    else:
        for rel, meta in spec["raw_files"].items():
            path = directory/rel
            input_file(path, meta["sha256"], RAW_SOURCES[name]+path.name, fetch_missing)
        raw_folder = Path(next(iter(spec["raw_files"]))).parent
        cache = directory/raw_folder.parent/"processed"/"data.pt"
        provenance = directory/"provenance.json"
        if not (cache.is_file() and provenance.is_file()):
            # Publish verified caches atomically; keep long PyG subpaths out of the staging prefix.
            with TemporaryDirectory(prefix=".g-", dir=PROJECT) as tmp:
                stage = Path(tmp)/name
                stage.mkdir()
                metadata = stage/provenance.name
                metadata.write_text(json.dumps(spec, indent=2)+"\n", encoding="utf-8")
                if not cache.is_file():
                    for rel in spec["raw_files"]:
                        raw = stage/rel
                        raw.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(directory/rel, raw)
                    dataset = _load_pyg_dataset(name, stage)
                    load_cached_graph(name, stage.parent)
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    Path(dataset.processed_paths[0]).replace(cache)
                metadata.replace(provenance)
        graph = load_cached_graph(name, directory.parent)
    if graph.digest != spec["graph_sha256"]:
        raise ValueError(f"Graph differs from the recorded study: {name}")
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--fetch-missing", action="store_true", help="Retrieve a missing raw input from its upstream source")
    args = parser.parse_args()
    for name in args.datasets:
        graph = prepare_bundled(name, args.fetch_missing)
        print(f"{name}: {graph.n:,} nodes, {graph.adjacency.nnz // 2:,} edges; verified", flush=True)


if __name__ == "__main__":
    main()
