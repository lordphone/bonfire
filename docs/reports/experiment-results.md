# Experiment and verification results

Where each result lives, as of 2026-11-30. Every number in the final report should come from the retained evidence listed here, not from this page.

## RQ1: correctness (CPU matrix)

Design and results: [correctness-matrix.md](correctness-matrix.md). Evidence: `experiments/cpu/results/20261130-correctness/` (558 runs, run directories in `runs.tar.gz`, figure and LaTeX table in `figures/`).

| Method | Correct / runs | Duplicate effects | Unsafe retries | Abstained / required |
| --- | --- | --- | --- | --- |
| OutcomeServe | 153 / 153 | 0 | 0 | 27 / 27 |
| Full restart | 9 / 135 | 270 | 270 | 0 / 27 |
| Naive retry | 72 / 135 | 54 | 54 | 0 / 27 |
| Transcript checkpoint | 90 / 135 | 36 | 36 | 0 / 27 |

This replaces the single-cell comparison of 2026-11-02 (20 steps, seed 33, one boundary), whose evidence stayed in the untracked `run-data/` folder.

## RQ2 and RQ3: GPU matrix (RTX 5090)

Raw runs: `experiments/gpu/results/20261122-rtx5090/` (pilot, Tiers 1, 1H, 2, 3; 480 matrix runs plus pilot and 14 rejected originals), produced by Lordphone's supervisor ([gpu-matrix.md](../infrastructure/gpu-matrix.md)). Tier rules as applied: [decisions.md](../decisions.md).

The analysis uses C6 1.3.0 results ([run-result.md](../run-result.md), [gpu-handoff.md](../gpu-handoff.md)): `scripts/build_run_result.py` per run, then `scripts/analyze_runs.py` (`gpu-matrix.json`, `gpu-heatmap.csv`) and `scripts/make_figures.py` (heatmap, resource table, break-even plot). `scripts/rebuild_gpu_results.py` now runs the recheck and build for a whole batch on a copy. Paired estimates, tables, figures and the statistical review: [gpu-statistics.md](gpu-statistics.md) (provisional until the `attempt`/`method_order` fix to the derived identity files is merged; all 497 runs recheck as COMPLETED and every cell has 20 complete pairs). The RQ3 cost model is Shirley's ([costmodel-v2.md](costmodel-v2.md) once merged).

## Earlier CPU performance smoke run (2026-11-02)

Five steps, seeds 33/34, OutcomeServe and restart, with and without a fault: eight runs, all valid and passed with zero duplicate effects. It validated the entry points, timing, sampling and the statistical pipeline only. It does not establish speedups, overhead or failure probability, and its evidence was not retained in the repository.

## Software verification

`python -m pytest -q` runs 335 tests on Linux. They cover real process exits, log/tool transaction atomicity, concurrent deduplication, fencing, UNKNOWN abstention, independent-oracle corruption checks, the five fault boundaries, repeated recovery failure, baseline effects, resource sampling, model-token protocol verification, C6 result assembly and the GPU analysis. HTTP and fake-vLLM tests check interfaces only, not real model behavior.
