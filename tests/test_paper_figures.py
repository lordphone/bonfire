"""Paper figures: drawn from retained results only, and regenerated identically."""

import csv
from pathlib import Path
import subprocess
import sys

import pytest

from analysis.correctness import ROW_FIELDS

ROOT = Path(__file__).resolve().parents[1]


def test_correctness_matrix_figure_is_reproducible(tmp_path):
    pytest.importorskip("matplotlib")
    rows = []
    for method in ("outcomeserve", "restart", "naive_retry", "transcript_checkpoint"):
        for seed in (33, 34):
            dup = 0 if method in ("outcomeserve", "naive_retry") else 2
            rows.append({"case": f"{method}-{seed}", "steps": 5, "seed": seed, "fault_tool": "decrement",
                         "fault_domain": "runner", "boundary": "POST_TOOL_COMMIT_PRE_RESULT_LOG", "method": method,
                         "valid": True, "expected_behavior": "complete", "observed_behavior": "complete",
                         "correct": dup == 0, "duplicate_effects": dup, "unsafe_retry": dup, "false_abstain": 0,
                         "missed_abstain": 0, "continued_after_abstain": 0, "actual_progress": 0.4, "reason": ""})
    with (tmp_path / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    outputs = []
    for name in ("a", "b"):
        done = subprocess.run([sys.executable, str(ROOT / "scripts/make_paper_figures.py"), "--output",
                               str(tmp_path / name), "--correctness", str(tmp_path)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        outputs.append(tmp_path / name)
    for file in ("rq1-correctness-matrix.pdf", "paper-figures-data.json"):
        assert (outputs[0] / file).read_bytes() == (outputs[1] / file).read_bytes(), file
    again = subprocess.run([sys.executable, str(ROOT / "scripts/make_paper_figures.py"), "--output", str(outputs[0]),
                            "--correctness", str(tmp_path)], capture_output=True, text=True)
    assert again.returncode == 2 and "output exists" in again.stderr
