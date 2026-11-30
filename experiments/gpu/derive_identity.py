"""Write the C6 1.3.0 `identity.json` and `runner-exit.json` for every GPU run.

    python3 experiments/gpu/derive_identity.py experiments/gpu/results/<id> [--vllm V --torch V]

Both files are derived from the supervisor's own records in each run directory
(`result.json`, `workload.json`, `resources.json`, `runner-boundary.json`,
`runner-events.jsonl`, `runtime.sqlite.gz`) and from `run.log`. Field names
follow docs/run-result.md. Files are created exclusively, so retained evidence
is never overwritten. Pilot runs and `rejected/` originals are included.

- `method_order` is the position actually executed within the pair, from the
  execution order in `run.log`. A rerun ran at the end of its tier, so it is
  usually 2 even when the schedule put it first.
- `actual_progress` is completed steps at the fault / 20: the fault hits step
  `int(20 × p) + 1` after its first token, so that step is not complete.
- `runtime_versions` are the image's package versions. The matrix result.json did
  not record them; pass the values read from the locked image (the defaults were
  read from it on 2026-11-29). The script refuses a run whose
  `environment_lock_sha256` differs from the current lock.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
EXIT_CODE = {"completed": 0, "protocol_failure": 1, "abstained": 3, "restart_required": 4, "model_error": 5}
STEPS = 20


def fixture_sha256(workload: dict) -> str:
    # Same encoding as the CPU harness: initial inventory plus the business requests.
    return hashlib.sha256(json.dumps({"inventory": workload["initial_inventory"], "requests": [
        {key: step[key] for key in ("tool_name", "args")} for step in workload["steps"]]},
        sort_keys=True).encode()).hexdigest()


def context_spec_id(run: Path, task_id: str, scratch: Path) -> str:
    database = scratch / "runtime.sqlite"
    with gzip.open(run / "runtime.sqlite.gz") as source, database.open("wb") as target:
        shutil.copyfileobj(source, target)
    connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
    try:
        row = connection.execute("SELECT context_spec_id FROM task_context WHERE task_id=?", (task_id,)).fetchone()
    finally:
        connection.close()
        database.unlink()
    if row is None:
        raise ValueError(f"{run}: no context binding for {task_id}")
    return row[0]


def prefix_at_fault(run: Path, fault_step: str) -> int | None:
    # The runner's first generation after the inference loss reports the durable prefix it replays.
    for line in (run / "runner-events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["event_type"] == "PREFILL_STARTED" and event["details"].get("step_id") == fault_step:
            return event["details"]["committed_prefix_tokens"]
    return None


def execution_order(root: Path) -> dict[tuple[str, int], int]:
    """(run_id, attempt) → global position. Attempt n is `rejected/<name>-n`; the kept run is the last."""
    order, seen = {}, {}
    lines = (root / "run.log").read_text().splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("{"):
            continue
        run_id = json.loads(line)["run"]
        seen[run_id] = seen.get(run_id, 0) + 1
        order[run_id, seen[run_id]] = index
    for (run_id, attempt) in list(order):
        if attempt == seen[run_id]:
            order[run_id, 0] = order[run_id, attempt]  # 0 = the kept run
    return order


def runs(root: Path):
    for pattern in ("pilot/*/*/result.json", "tier-*/*/*/result.json", "tier-*/*/rejected/*/result.json"):
        yield from (path.parent for path in sorted(root.glob(pattern)))


def attempt(run: Path) -> int:
    return int(run.name.rsplit("-", 1)[1]) if run.parent.name == "rejected" else 0


def tier(run: Path, root: Path) -> str:
    top = run.relative_to(root).parts[0]
    return "pilot" if top == "pilot" else top.removeprefix("tier-")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--vllm", default="0.32.0+cu129")
    parser.add_argument("--torch", default="2.13.0+cu129")
    args = parser.parse_args()
    root = args.root
    lock_sha = hashlib.sha256((ROOT / "infra/environment.lock.json").read_bytes()).hexdigest()
    order = execution_order(root)
    all_runs = list(runs(root))
    results = {run: json.loads((run / "result.json").read_text()) for run in all_runs}
    kept = {(tier(run, root), r["cell"], r["seed"], r["method"]): run
            for run, r in results.items() if attempt(run) == 0}
    written = 0
    with tempfile.TemporaryDirectory() as scratch:
        for run, result in results.items():
            if result["environment_lock_sha256"] != lock_sha:
                raise SystemExit(f"{run}: ran under a different environment lock")
            workload = json.loads((run / "workload.json").read_text())
            gpu = json.loads((run / "resources.json").read_text())["gpu_identity"][0]
            run_tier = tier(run, root)
            if run_tier == "pilot":
                # Pilot plan order: fault-free OutcomeServe, then OutcomeServe and restart at 8K / 50%.
                method_order = 1 if result["method"] == "outcomeserve" else 2
            else:
                other = "restart" if result["method"] == "outcomeserve" else "outcomeserve"
                partner = kept[run_tier, result["cell"], result["seed"], other]
                mine = order[result["run_id"], attempt(run)]
                method_order = 1 if mine < order[results[partner]["run_id"], 0] else 2
            no_fault = result["no_fault"]
            identity = {
                "run_id": result["run_id"], "task_id": workload["task_id"], "seed": result["seed"],
                "method": result["method"], "tier": run_tier, "no_fault": no_fault,
                "fault_domain": result["fault_domain"], "boundary": result["boundary"],
                "prefix_target_tokens": result["target_initial_prefix"],
                "requested_progress": None if no_fault else result["requested_progress"],
                "actual_progress": 1.0 if no_fault else (int(result["fault_step"].removeprefix("step-")) - 1) / STEPS,
                "apc": result["apc"], "method_order": method_order,
                "configuration_id": result["configuration_id"],
                "context_spec_id": context_spec_id(run, workload["task_id"], Path(scratch)),
                "business_fixture_sha256": fixture_sha256(workload),
                "hardware_id": result["gpu_uuid"], "gpu_name": gpu["name"], "driver_version": gpu["driver"],
                "runtime_versions": {"vllm": args.vllm, "torch": args.torch},
                "environment_lock_sha256": result["environment_lock_sha256"],
            }
            if result["method"] == "outcomeserve" and not no_fault:
                tokens = prefix_at_fault(run, result["fault_step"])
                if tokens is not None:
                    identity["actual_prefix_tokens_at_fault"] = tokens
            code = EXIT_CODE[result["runner_exit"]]
            runner_exit = {"exit_code": code, "failure_reason": None if code == 0 else result.get("failure_reason")}
            for name, content in (("identity.json", identity), ("runner-exit.json", runner_exit)):
                with (run / name).open("x") as stream:  # never overwrite
                    stream.write(json.dumps(content, indent=2) + "\n")
            written += 1
    print(f"wrote identity.json and runner-exit.json for {written} runs")


if __name__ == "__main__":
    sys.exit(main())
