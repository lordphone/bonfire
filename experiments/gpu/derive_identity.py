"""Write the C6 1.3.0 `identity.json` and `runner-exit.json` for every GPU run.

    python3 experiments/gpu/derive_identity.py experiments/gpu/results/<id> [--replace] [--vllm V --torch V]

Both files are derived from the supervisor's own records in each run directory
(`result.json`, `workload.json`, `resources.json`, `runner-boundary.json`,
`runner-events.jsonl`, `runtime.sqlite.gz`) and from `run.log`. Field names
follow docs/run-result.md. Only these two derived files are written; retained
evidence is never touched. They are created exclusively unless `--replace` is
given, which rewrites existing derived files. Pilot runs and `rejected/`
originals are included.

- `attempt` is the execution number of the planned run: `rejected/<name>-N` is
  attempt N, and the kept run is the last attempt.
- `method_order` is the run's position relative to its partner's first attempt,
  from the execution order in `run.log`. First attempts ran back to back as
  scheduled; a rerun ran at the end of its tier, after its partner, so it is 2.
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


def execution_order(root: Path) -> tuple[dict[tuple[str, int], int], dict[str, int]]:
    """(run_id, attempt) → position in run.log, and the number of executions per run_id."""
    order, seen = {}, {}
    for index, line in enumerate((root / "run.log").read_text().splitlines()):
        if not line.startswith("{"):
            continue
        run_id = json.loads(line)["run"]
        seen[run_id] = seen.get(run_id, 0) + 1
        order[run_id, seen[run_id]] = index
    return order, seen


def runs(root: Path):
    for pattern in ("pilot/*/*/result.json", "tier-*/*/*/result.json", "tier-*/*/rejected/*/result.json"):
        yield from (path.parent for path in sorted(root.glob(pattern)))


def attempt(run: Path) -> int:
    """Execution number: `rejected/<name>-N` is attempt N; the kept run follows its rejected attempts."""
    if run.parent.name == "rejected":
        return int(run.name.rsplit("-", 1)[1])
    return len(list((run.parent / "rejected").glob(run.name + "-*"))) + 1


def tier(run: Path, root: Path) -> str:
    top = run.relative_to(root).parts[0]
    return "pilot" if top == "pilot" else top.removeprefix("tier-")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replace", action="store_true", help="rewrite existing identity.json / runner-exit.json")
    parser.add_argument("--vllm", default="0.32.0+cu129")
    parser.add_argument("--torch", default="2.13.0+cu129")
    args = parser.parse_args()
    root = args.root
    lock_sha = hashlib.sha256((ROOT / "infra/environment.lock.json").read_bytes()).hexdigest()
    order, executions = execution_order(root)
    all_runs = list(runs(root))
    results = {run: json.loads((run / "result.json").read_text()) for run in all_runs}
    attempts = {run: attempt(run) for run in results}
    for run, result in results.items():
        if tier(run, root) != "pilot" and executions.get(result["run_id"]) != max(
                n for other, n in attempts.items() if results[other]["run_id"] == result["run_id"]
                and tier(other, root) == tier(run, root)):
            raise SystemExit(f"{run}: run.log executions do not match the run directories")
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
                partner_first = order[result["run_id"].removesuffix(result["method"]) + other, 1]
                method_order = 1 if order[result["run_id"], attempts[run]] < partner_first else 2
            no_fault = result["no_fault"]
            identity = {
                "run_id": result["run_id"], "task_id": workload["task_id"], "seed": result["seed"],
                "method": result["method"], "tier": run_tier, "no_fault": no_fault,
                "fault_domain": result["fault_domain"], "boundary": result["boundary"],
                "prefix_target_tokens": result["target_initial_prefix"],
                "requested_progress": None if no_fault else result["requested_progress"],
                "actual_progress": 1.0 if no_fault else (int(result["fault_step"].removeprefix("step-")) - 1) / STEPS,
                "attempt": attempts[run], "apc": result["apc"], "method_order": method_order,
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
                with (run / name).open("w" if args.replace else "x") as stream:  # derived files only
                    stream.write(json.dumps(content, indent=2) + "\n")
            written += 1
    print(f"wrote identity.json and runner-exit.json for {written} runs")


if __name__ == "__main__":
    sys.exit(main())
