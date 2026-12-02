"""Run the Cora example or the complete experiment from a source checkout."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from .storage import CFG, HERE, OUT


def run(stage, *args):
    command = [sys.executable, "-m", f"cs_arrivals.{stage}", *map(str, args)]
    print("Running", " ".join(command[2:]), flush=True)
    subprocess.run(command, cwd=HERE.parent, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["example", "full"])
    parser.add_argument("--device", default="cpu", help="Training and propagation device, e.g. cpu or cuda:0")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent evaluation workers")
    parser.add_argument("--output", type=Path, help="Results directory for this run")
    args = parser.parse_args()
    full = args.scope == "full"
    datasets = CFG["datasets"] if full else ["Cora"]
    count = CFG["splits"] if full else 1
    first = CFG["first_seed"]
    output = (args.output or HERE.parent/"work"/args.scope/"results").resolve()
    if output == OUT.resolve():
        parser.error("Choose a new results directory for training. The published databases are compacted.")
    if (output/"storage.json").is_file():
        parser.error("This run has already been compacted. Choose a fresh --output to retrain it.")
    if args.workers < 1:
        parser.error("--workers must be at least one")
    common = ["--datasets", *datasets, "--start", first, "--stop", first+count, "--output", output]
    run("prepare", "--datasets", *datasets)
    run("fit", *common, "--device", args.device)
    run("evaluate", *common, "--workers", args.workers)
    run("crossed", *common, "--workers", args.workers, "--device", args.device)
    if full:
        run("base_reference", "--device", args.device, "--output", output/"base.sqlite")
        run("verify_crossed", "--device", args.device, "--output", output)
    run("audit", "--datasets", *datasets, "--first", first, "--count", count, "--device", args.device,
        "--output", output, *([] if full else ["--partial"]))
    if full:
        for stage in ("report", "degree_effects", "interpretation", "base_report", "split_audit", "selection_report", "timing", "plots"):
            run(stage, "--output", output)
        run("audit", "--reports-only", "--output", output)
        run("compact", "--output", output)
        run("write_findings", "--output", output)
        for name in ("DESIGN.md", "references/base/REPORT.md"):
            destination = output.parent/name
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(HERE.parent/name, destination)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
