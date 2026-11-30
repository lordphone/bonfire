"""Fixes from Lordphone's end-to-end review of the C6 GPU analysis on the real 5090 matrix."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from analysis.pipeline import gpu_matrix_analysis, paired_comparison
from analysis.runresult import assemble, fixture_sha256
from test_run_results import GOOD_RESOURCES, events, identity, protocol_report, verification
from workloads import make_inventory_workload

ROOT = Path(__file__).resolve().parents[1]
NO_RESOURCES = {**GOOD_RESOURCES, "measurement_valid": False, "unsampled_pids": [4242]}


def run(method, seed=33, *, total, attempt=None, resources=GOOD_RESOURCES, fault=True, **extra):
    ident = identity(method, seed, no_fault=not fault, **extra)
    if attempt is not None:
        ident["attempt"] = attempt
    rows = events(ident, fault=total / 2 if fault else None, token=total / 2 + 5 if fault else None, verified=total)
    return assemble(ident, rows, verification(), resources, runner_exit_code=0, protocol=protocol_report(ident))


def test_resource_sampling_gap_excludes_the_pair_from_resource_metrics_only():
    rows = [run("restart", total=70), run("outcomeserve", total=60, resources=NO_RESOURCES),
            run("restart", 34, total=72), run("outcomeserve", 34, total=61)]
    timing = paired_comparison(rows, metric="fault_to_verified_seconds")
    assert timing["complete_pairs"] == 2 and timing["estimate"] is not None
    cpu = paired_comparison(rows, metric="resources.process_cpu_seconds")
    assert cpu["complete_pairs"] == 1 and cpu["estimate"] is not None and not cpu["incomplete_pairs"]
    assert cpu["excluded_pairs"] == [{"pair_key": rows[1]["pair_key"], "method": "outcomeserve",
                                      "reason": "resource sampling incomplete"}]


def test_the_first_established_attempt_counts_and_reruns_are_listed_not_dropped():
    original = run("outcomeserve", total=60, attempt=1, resources=NO_RESOURCES)
    rerun = run("outcomeserve", total=55, attempt=2)  # faster, but later: must not replace the original
    rows = [run("restart", total=70), original, rerun]
    comparison = paired_comparison(rows)
    assert comparison["estimate"]["mean_restart_minus_outcomeserve"] == pytest.approx(5)
    assert comparison["superseded_attempts"] == [{"pair_key": rerun["pair_key"], "method": "outcomeserve",
                                                  "attempt": 2, "outcome": "COMPLETED"}]


def test_an_invalid_first_attempt_gives_way_to_its_rerun():
    ident = identity("outcomeserve")
    ident["attempt"] = 1
    invalid = assemble(ident, events(ident, verified=60), verification(), GOOD_RESOURCES, runner_exit_code=0,
                       protocol=protocol_report(ident))  # no FAULT_APPLIED: the fault was never established
    assert invalid["outcome"] == "INVALID"
    comparison = paired_comparison([run("restart", total=70), invalid, run("outcomeserve", total=58, attempt=2)])
    assert comparison["estimate"]["mean_restart_minus_outcomeserve"] == pytest.approx(6)


def test_two_runs_with_the_same_attempt_are_refused():
    with pytest.raises(ValueError, match="duplicate attempt"):
        paired_comparison([run("restart", total=70), run("outcomeserve", total=60), run("outcomeserve", total=55)])


def test_replacement_worker_time_uses_the_real_supervisor_events():
    ident = identity()
    rows = events(ident, fault=30, token=50, verified=60)
    for name, seconds, instance in (("INFERENCE_START_REQUESTED", 1, 1), ("INFERENCE_READY", 21, 1),
                                    ("INFERENCE_START_REQUESTED", 30.5, 2), ("INFERENCE_READY", 49, 2)):
        rows.append({**rows[0], "event_type": name, "monotonic_ns": int(seconds * 1e9), "details": {"instance": instance}})
    result = assemble(ident, rows, verification(), GOOD_RESOURCES, runner_exit_code=0, protocol=protocol_report(ident))
    assert result["inference_restart_seconds"] == pytest.approx(18.5)


def test_business_violation_outranks_a_model_error_exit():
    ident = identity()
    result = assemble(ident, events(ident, fault=30, verified=60, failed=True), verification(duplicates=2, success=False),
                      GOOD_RESOURCES, runner_exit_code=5, failure_reason="malformed call")
    assert result["outcome"] == "RECOVERY_VIOLATION"


def test_tier_1h_output_is_a_diagnostic_not_a_run_recommendation():
    rows = []
    for seed in range(1, 21):
        for prefix in (2048, 8192, 16384):
            rows += [run("restart", seed, total=60 + (seed % 3), prefix=prefix),
                     run("outcomeserve", seed, total=58 + (seed % 5) * 0.3, prefix=prefix),
                     run("restart", seed, total=30, fault=False, prefix=prefix),
                     run("outcomeserve", seed, total=31 + (seed % 4), fault=False, prefix=prefix)]
    precision = gpu_matrix_analysis(rows)["tier_1H_precision"]
    assert "extend_tier_1H" not in precision and precision["H_pairs"] == {2048: 20, 8192: 20, 16384: 20}
    assert isinstance(precision["width_exceeds_threshold"], bool) and "decisions.md" in precision["note"]


def test_gpu_results_do_not_fill_the_legacy_outputs(tmp_path):
    rows = [run("restart", total=70), run("outcomeserve", total=60),
            run("restart", total=30, fault=False), run("outcomeserve", total=31, fault=False),
            run("restart", 7, total=70, tier="pilot"), run("outcomeserve", 7, total=60, tier="pilot")]
    for index, row in enumerate(rows):
        (tmp_path / f"r{index}").mkdir()
        (tmp_path / f"r{index}" / "result.json").write_text(json.dumps(row))
    done = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_runs.py"), "--results-root", str(tmp_path),
                           "--output", str(tmp_path / "out")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp_path / "out/break-even.json").read_text()) == {}
    with (tmp_path / "out/heatmap-cells.csv").open() as stream:
        assert list(csv.DictReader(stream)) == []
    matrix = json.loads((tmp_path / "out/gpu-matrix.json").read_text())
    assert matrix["cells"][0]["break_even"]["break_even_q"] == pytest.approx(1 / 11)


def test_builder_needs_an_identity_and_checks_it_against_the_run_files(tmp_path):
    builder = [sys.executable, str(ROOT / "scripts/build_run_result.py")]
    missing = subprocess.run(builder + [str(tmp_path)], capture_output=True, text=True)
    assert missing.returncode == 2 and "cannot be assigned" in missing.stderr
    workload = make_inventory_workload("t", seed=33, steps=20)
    ident = identity(task_id="t", business_fixture_sha256=fixture_sha256(workload))
    rows = events(ident, fault=30, token=40, verified=60)
    (tmp_path / "identity.json").write_text(json.dumps(ident))
    (tmp_path / "measurements.jsonl").write_text("".join(json.dumps(e) + "\n" for e in rows[:-2] + rows[-1:]))
    (tmp_path / "runner-events.jsonl").write_text(json.dumps(rows[-2]) + "\n")  # FIRST_NEW_TOKEN is the runner's
    (tmp_path / "verification.json").write_text(json.dumps(
        {"business": {**verification(), "task_id": "t"}, "protocol": protocol_report(ident)}))
    (tmp_path / "resources.json").write_text(json.dumps(GOOD_RESOURCES))
    (tmp_path / "runner-exit.json").write_text(json.dumps({"exit_code": 0}))
    (tmp_path / "workload.json").write_text(json.dumps(workload))
    done = subprocess.run(builder + [str(tmp_path), "--output", str(tmp_path / "a.json")], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads((tmp_path / "a.json").read_text())["fault_to_first_new_token_seconds"] == 10  # default events
    workload["initial_inventory"]["item-a"] += 1
    (tmp_path / "workload.json").write_text(json.dumps(workload))
    wrong = subprocess.run(builder + [str(tmp_path), "--output", str(tmp_path / "b.json")], capture_output=True, text=True)
    result = json.loads((tmp_path / "b.json").read_text())
    assert wrong.returncode == 2 and result["outcome"] == "INVALID"
    assert result["invalid_reasons"] == ["workload.json does not match business_fixture_sha256"]
