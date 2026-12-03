#!/usr/bin/env python3
"""Write the GPU runs selected by the main analysis in the runs.csv format.

    python scripts/export_selected_runs.py run-data/gpu-results experiments/gpu/results/20261122-rtx5090 \
        --output experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv

The cost model (``python -m analysis.costmodel --matrix``) reads a runs.csv. The batch's
own runs.csv lists the kept reruns, while ``analyze_runs.py`` uses the first attempt of
each pair (``analysis.pipeline.select_attempts``). This script applies that same selection
to the rebuilt C6 results, takes each selected run's columns from its raw supervisor
result in the batch, and sets ``valid``/``passed`` from the C6 result, so the cost model
and the paired statistics use the same runs. Pilot runs are left out, as in the analysis.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pipeline import select_attempts  # noqa: E402

FIELDS = ["tier", "cell", "seed", "method", "valid", "passed", "fault_applied", "initial_prefix_tokens",
          "final_prefix_tokens", "duplicate_effects", "task_to_verified_seconds", "fault_to_verified_seconds",
          "fault_to_first_new_token_seconds", "fault_to_replacement_ready_seconds", "failure_reason"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_root", type=Path, help="C6 results tree from rebuild_gpu_results.py")
    parser.add_argument("batch", type=Path, help="raw GPU batch directory with the supervisor's result.json files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output exists")
    records = []
    for path in sorted(args.results_root.rglob("result.json")):
        relative = path.parent.relative_to(args.results_root)
        if relative.parts[0] == "pilot":
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        record["_relative"] = relative
        records.append(record)
    selected, superseded = select_attempts(records)
    rows = []
    for record in selected.values():
        raw = json.loads((args.batch / record["_relative"] / "result.json").read_text(encoding="utf-8"))
        if raw["run_id"] != record["run_id"]:
            raise SystemExit(f"{record['_relative']}: raw and C6 run_id differ")
        row = {"tier": record["gpu_matrix"]["tier"], **{key: raw.get(key) for key in FIELDS[1:]}}
        row.update(valid=record["valid"], passed=record["passed"])
        rows.append(row)
    rows.sort(key=lambda r: (r["tier"], r["cell"], r["seed"], r["method"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"selected_runs": len(rows), "superseded_attempts": len(superseded), "output": str(args.output)}))


if __name__ == "__main__":
    main()
