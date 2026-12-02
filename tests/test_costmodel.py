import csv
from dataclasses import replace
import json
from statistics import median

import pytest

from analysis.costmodel import (MAX_MODEL_LEN, FixedCosts, LoggingCost, TaskShape, calibrate_from_spike,
                                fit_logging_cost, fixed_costs_from_cell, matrix_measurements, matrix_predictions,
                                measure_log_overhead, one_fault_saving, recovery_seconds, validate_on_matrix,
                                validate_on_spike)
from analysis.costmodel.__main__ import main as costmodel_main
from analysis.pipeline import break_even_curve
from experiments.common import ROOT

SPIKE = ROOT / "experiments" / "spike" / "results" / "20261103-rtx5090"
MATRIX = ROOT / "experiments" / "gpu" / "results" / "20261122-rtx5090" / "runs.csv"
FIXED = FixedCosts(detect=0.007, teardown=0.0006, runner_start=0.033, reconcile=0.0012)


@pytest.fixture(scope="module")
def cal():
    return calibrate_from_spike(SPIKE)


def test_calibration_reproduces_the_standalone_spike_medians(cal):
    rows = json.loads((SPIKE / "prefill-apc-off" / "summary.json").read_text())
    for tokens in (2048, 8192, 16384):
        measured = median(r["prefill_s"] for r in rows if r["tokens"] == tokens and r["pass"] == "first")
        assert cal.prefill(tokens) == pytest.approx(measured, rel=0.06)
    assert cal.prefill(16384, cached=True) < cal.prefill(2048)  # a full-prefix hit is cheaper than any miss
    assert cal.decode_rate(2048) > cal.decode_rate(16384)
    with pytest.raises(ValueError):
        cal.prefill(MAX_MODEL_LEN + 1)


def test_model_predicts_every_spike_recovery_cell_including_the_held_out_one():
    report = validate_on_spike(SPIKE)
    errors = {cell["cell"]: cell["relative_error"] for cell in report["cells"]}
    assert set(errors) == {"inference kill, APC off", "runner kill, APC off", "runner kill, APC on"}
    assert all(abs(error) < 0.05 for error in errors.values()), errors
    held_out = next(c for c in report["cells"] if c["cell"] == "runner kill, APC on")
    assert "held out" in held_out["basis"]


def test_inference_restart_never_counts_a_cache_hit(cal):
    lost = recovery_seconds(cal, FIXED, domain="inference", prefix_tokens=10_000, apc=True)
    survived = recovery_seconds(cal, FIXED, domain="runner", prefix_tokens=10_000, apc=True)
    assert not lost["cache_hit"] and survived["cache_hit"]
    assert lost["components"]["replay_prefill"] == pytest.approx(cal.prefill(10_000))
    assert lost["components"]["startup"] == cal.worker_startup


def test_saving_grows_with_progress_and_prefix(cal):
    def saving(prefix, progress):
        task = TaskShape(initial_prefix=prefix)
        return one_fault_saving(cal, FIXED, task, progress=progress, domain="inference", apc=False)["S"]

    assert saving(8192, 0.1) < saving(8192, 0.5) < saving(8192, 0.9)
    assert saving(2048, 0.5) < saving(8192, 0.5) < saving(16384, 0.5)
    # Faulting in the first step leaves nothing to redo, so resuming cannot win.
    assert saving(8192, 0.0) < 0


def test_matrix_break_even_matches_the_pipeline_definition(cal):
    cells = matrix_predictions(cal, FIXED, logging=0.02)
    assert len(cells) == 9
    for cell in cells:
        expected = break_even_curve(cell["H"], cell["S"])["break_even_q"]
        assert cell["break_even_q"] == pytest.approx(expected)
        assert cell["H"] == pytest.approx(20 * 0.02)


def test_task_shape_round_trips_through_pilot_prefix_lengths():
    shape = TaskShape(steps=5, initial_prefix=3000, step_prompt=37, generated=28, tool_result=19)
    rows, committed = [], shape.initial_prefix
    for _ in range(shape.steps):
        prompt = committed + shape.step_prompt
        committed = prompt + shape.generated + shape.tool_result
        rows.append({"prompt_tokens": prompt, "generated_tokens": shape.generated, "committed_prefix_tokens": committed})
    assert TaskShape.from_pilot(rows) == shape


def test_log_overhead_measures_real_prepare_and_commit():
    overhead = measure_log_overhead(steps=5, repeats=1)
    assert overhead["n"] == 5 and 0 < overhead["per_step_s"] < 1


def test_cli_writes_json_and_markdown_reports(tmp_path):
    assert costmodel_main(["--spike", str(SPIKE), "--out", str(tmp_path), "--log-repeats", "1"]) == 0
    report = json.loads((tmp_path / "costmodel.json").read_text())
    assert report["version"] == "constant-logging"
    assert len(report["spike_validation"]["cells"]) == 3 and len(report["predictions"]) == 3
    assert "held out" in (tmp_path / "costmodel.md").read_text()


def test_logging_cost_fit_recovers_its_parameters():
    truth, shape = LoggingCost(base=0.02, per_token=2e-5), TaskShape()
    h = {p: truth.task_seconds(TaskShape(initial_prefix=p)) for p in (2048, 8192, 16384)}
    fitted = fit_logging_cost(h, shape)
    assert fitted.base == pytest.approx(truth.base, rel=1e-6)
    assert fitted.per_token == pytest.approx(truth.per_token, rel=1e-6)


def test_logging_enters_delta_t_after_the_fault_and_s_on_every_step(cal):
    task, cost = TaskShape(initial_prefix=8192), LoggingCost(base=0.02, per_token=2e-5)
    common = dict(domain="inference", apc=False)
    lost = []
    for progress in (0.1, 0.5, 0.9):
        v1 = one_fault_saving(cal, FIXED, task, progress=progress, **common)
        v2 = one_fault_saving(cal, FIXED, task, progress=progress, **common, logging=cost)
        assert v1["S"] == v1["delta_t"]  # no logging term at all
        assert v1["delta_t"] - v2["delta_t"] == pytest.approx(cost.steps(task, v2["completed_steps"], 20))
        assert v2["delta_t"] - v2["S"] == pytest.approx(cost.steps(task, 0, v2["completed_steps"]))
        assert v1["S"] - v2["S"] == pytest.approx(cost.task_seconds(task))  # the whole H, wherever the fault is
        lost.append(v1["delta_t"] - v2["delta_t"])
    assert lost[0] > lost[1] > lost[2] > 0


def synthetic_matrix(path, cal, cost, shape):
    """A runs.csv whose means are exactly v2's: this tests the plumbing, not the model."""
    recovery = json.loads((SPIKE / "recovery.json").read_text())
    fixed = fixed_costs_from_cell(next(rows for name, rows in recovery.items() if name.startswith("Inference kill")))
    rows = []
    for prefix in (2048, 8192, 16384):
        task = replace(shape, initial_prefix=prefix)
        for progress in (None, 0.1, 0.5, 0.9):
            cell = f"p{prefix // 1024}k-" + ("nofault" if progress is None else f"f{round(progress * 100)}")
            if progress is None:
                whole, delta = -cost.task_seconds(task), None
            else:
                saving = one_fault_saving(cal, fixed, task, progress=progress, domain="inference", apc=False, logging=cost)
                whole, delta = saving["S"], saving["delta_t"]
            for seed in (1, 2):
                for method in ("outcomeserve", "restart"):
                    extra = method == "restart"
                    rows.append({"cell": cell, "seed": str(seed), "method": method, "valid": "True", "passed": "True",
                                 "initial_prefix_tokens": str(prefix), "final_prefix_tokens": str(task.prefix_after(20)),
                                 "task_to_verified_seconds": str(60.0 + seed + extra * whole),
                                 "fault_to_verified_seconds": "" if delta is None else str(40.0 + seed + extra * delta),
                                 "fault_to_first_new_token_seconds": "" if delta is None else "20.0"})
    write_rows(path, rows)
    return rows


def write_rows(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


COST, SHAPE = LoggingCost(base=0.02, per_token=2e-5), TaskShape(step_prompt=30, generated=30, tool_result=19)


def test_matrix_validation_reads_back_a_consistent_matrix(cal, tmp_path):
    synthetic_matrix(tmp_path / "runs.csv", cal, COST, SHAPE)
    report = validate_on_matrix(SPIKE, tmp_path / "runs.csv")
    assert sum(report["task_shape"][k] for k in ("step_prompt", "generated", "tool_result")) == 79
    errors = report["mean_abs_error_s"]
    assert all(errors[k] == pytest.approx(0, abs=1e-6) for k in ("v2_delta_t", "v2_S", "v2_logging_before_fault"))
    assert errors["v1_delta_t"] > 0.5
    assert all(h["left_out_H"] == pytest.approx(h["measured_H"], rel=1e-6) for h in report["H"])
    assert len(report["cells"]) == 9 and report["missing_cells"] == []


def test_partial_matrix_lists_missing_cells_instead_of_failing(cal, tmp_path):
    rows = synthetic_matrix(tmp_path / "full.csv", cal, COST, SHAPE)
    write_rows(tmp_path / "tier1.csv", [r for r in rows if r["cell"].endswith(("f50", "nofault"))])
    report = validate_on_matrix(SPIKE, tmp_path / "tier1.csv")
    assert [c["cell"] for c in report["cells"]] == ["p2k-f50", "p8k-f50", "p16k-f50"]
    assert len(report["missing_cells"]) == 6
    write_rows(tmp_path / "faults.csv", [r for r in rows if not r["cell"].endswith("nofault")])
    with pytest.raises(ValueError, match="fault-free pairs"):
        validate_on_matrix(SPIKE, tmp_path / "faults.csv")


def test_failed_and_unpaired_rows_never_enter_a_mean(cal, tmp_path):
    rows = synthetic_matrix(tmp_path / "full.csv", cal, COST, SHAPE)
    before = matrix_measurements(tmp_path / "full.csv")["cells"]["p2k-f50"]
    failed = [{**r, "seed": "8", "task_to_verified_seconds": "9999", "fault_to_verified_seconds": "9999",
               "passed": str(r["method"] == "restart")} for r in rows if r["cell"] == "p2k-f50" and r["seed"] == "1"]
    unpaired = [{**r, "seed": "9", "task_to_verified_seconds": "9999", "fault_to_verified_seconds": "9999"}
                for r in rows if r["cell"] == "p2k-f50" and r["seed"] == "1" and r["method"] == "restart"]
    write_rows(tmp_path / "extra.csv", rows + failed + unpaired)
    assert matrix_measurements(tmp_path / "extra.csv")["cells"]["p2k-f50"] == before


# Pinned to the committed matrix so a formula slip cannot pass: (delta_t, whole-task S, q = H / (H + S)).
MEASURED = {"p2k-f10": (-0.94, -1.07, None), "p2k-f50": (1.71, 1.24, 0.56), "p2k-f90": (5.04, 3.85, 0.29),
            "p8k-f10": (-2.77, -3.06, None), "p8k-f50": (3.66, 2.34, 0.65), "p8k-f90": (11.02, 7.65, 0.37),
            "p16k-f10": (-5.05, -5.60, None), "p16k-f50": (9.21, 6.52, 0.55), "p16k-f90": (23.01, 17.07, 0.32)}


def test_real_matrix_means_and_break_even_use_the_whole_task():
    report = validate_on_matrix(SPIKE, MATRIX)
    assert {h["prefix"]: round(h["measured_H"], 2) for h in report["H"]} == {2048: 1.60, 8192: 4.41, 16384: 7.89}
    assert {c["cell"] for c in report["cells"]} == set(MEASURED)
    for cell in report["cells"]:
        delta_t, whole, q = MEASURED[cell["cell"]]
        assert cell["pairs"] == 20
        assert cell["measured_delta_t"] == pytest.approx(delta_t, abs=0.006)
        assert cell["measured_S"] == pytest.approx(whole, abs=0.006)
        assert cell["measured_break_even_q"] == (None if q is None else pytest.approx(q, abs=0.006))
    errors = report["mean_abs_error_s"]
    assert errors["v1_delta_t"] == pytest.approx(2.37, abs=0.01) and errors["v2_delta_t"] == pytest.approx(0.39, abs=0.01)
    assert errors["v2_S"] == pytest.approx(0.56, abs=0.01)


def test_cli_v2_reports_matrix_comparison(tmp_path):
    assert costmodel_main(["--spike", str(SPIKE), "--matrix", str(MATRIX), "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "costmodel.json").read_text())
    assert report["version"] == "v2" and len(report["matrix_validation"]["cells"]) == 9
    q = {(c["initial_prefix"], c["progress"]): c["break_even_q"] for c in report["predictions"]["inference, APC off"]}
    assert q[16384, 0.9] == pytest.approx(0.33, abs=0.006) and q[16384, 0.1] is None
    text = (tmp_path / "costmodel.md").read_text()
    assert "Measured break-even" in text and "Hypothetical, not measured" in text
