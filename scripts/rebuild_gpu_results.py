#!/usr/bin/env python3
"""Recheck and rebuild C6 results for a returned GPU batch, without touching it.

    python scripts/rebuild_gpu_results.py experiments/gpu/results/20261122-rtx5090 \
        --work run-data/gpu-rechecked --results run-data/gpu-results

Applies docs/gpu-handoff.md section 4 to every run directory that has an
``identity.json``, on a copy:

1. copy the batch to ``--work`` (a new directory) and decompress each
   ``runtime.sqlite.gz`` there;
2. independently recheck each run into ``verification-rechecked.json``:
   restart gets ``--business-only``; OutcomeServe gets the model-mode protocol
   check plus business (checkpoint ``halted`` after exit 3, ``in_progress`` after
   a model error, exit 5, otherwise ``completed``);
3. build one ``result.json`` per run into ``--results`` (a new directory) with the
   same relative path, so ``analyze_runs.py --results-root`` sees one result per run.

A failed check is kept and built into a failed result, never dropped. CLI errors
are written next to the run as ``recheck.stderr.txt`` and counted. Directories
without ``identity.json`` cannot be assigned to a planned cell; they are listed,
not guessed. The batch itself is only read.
"""

import argparse
import collections
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)


def recheck(run_dir: Path) -> dict:
    identity = json.loads((run_dir / "identity.json").read_text(encoding="utf-8"))
    database = run_dir / "runtime.sqlite"
    if not database.exists():
        packed = run_dir / "runtime.sqlite.gz"
        if not packed.exists():
            return {"stage": "verify", "error": "no runtime.sqlite or runtime.sqlite.gz"}
        with gzip.open(packed, "rb") as source, database.open("xb") as target:
            shutil.copyfileobj(source, target)
    args = [SCRIPTS / "verify_run.py", "--db", database, "--workload", run_dir / "workload.json",
            "--output", run_dir / "verification-rechecked.json"]
    if identity["method"] == "restart":
        args.append("--business-only")
    else:
        exit_code = json.loads((run_dir / "runner-exit.json").read_text(encoding="utf-8")).get("exit_code")
        checkpoint = {3: "halted", 5: "in_progress"}.get(exit_code, "completed")
        args += ["--token-source", "model", "--with-business", "--checkpoint", checkpoint]
    checked = run(*args)
    # 0 = checks passed, 1 = a recorded failed check (kept); anything else is a CLI error.
    if checked.returncode not in (0, 1):
        (run_dir / "recheck.stderr.txt").write_text(checked.stderr, encoding="utf-8")
        return {"stage": "verify", "error": checked.stderr.strip().splitlines()[-1:] or ["unknown"]}
    return {"stage": "verified", "checks_passed": checked.returncode == 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch", type=Path, help="returned GPU batch directory (read only)")
    parser.add_argument("--work", type=Path, required=True, help="new directory for the rechecked copy")
    parser.add_argument("--results", type=Path, required=True, help="new directory for result.json files")
    args = parser.parse_args(argv)
    for path in (args.work, args.results):
        if path.exists():
            parser.error(f"{path} exists; derived datasets are written once into new directories")
    shutil.copytree(args.batch, args.work)
    args.results.mkdir(parents=True)
    runs = sorted(path.parent for path in args.work.rglob("identity.json"))
    unassigned = sorted(str(path.parent.relative_to(args.work)) for path in args.work.rglob("result.json")
                        if not (path.parent / "identity.json").exists())
    outcomes, problems = collections.Counter(), []
    for run_dir in runs:
        relative = run_dir.relative_to(args.work)
        state = recheck(run_dir)
        if "error" in state:
            problems.append({"run": str(relative), **state})
            continue
        output = args.results / relative / "result.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        built = run(SCRIPTS / "build_run_result.py", run_dir, "--verification-file", "verification-rechecked.json",
                    "--output", output)
        if built.returncode not in (0, 2):
            problems.append({"run": str(relative), "stage": "build", "error": built.stderr.strip().splitlines()[-1:]})
            continue
        result = json.loads(output.read_text(encoding="utf-8"))
        outcomes[result["outcome"]] += 1
        if not state["checks_passed"]:
            outcomes["failed_recheck"] += 1
    summary = {"batch": str(args.batch), "runs": len(runs), "outcomes": dict(sorted(outcomes.items())),
               "problems": problems, "directories_without_identity": unassigned}
    (args.results / "rebuild-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "directories_without_identity"}
                     | {"directories_without_identity": len(unassigned)}))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
