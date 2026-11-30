# CPU correctness matrix (RQ1): retained evidence, 2026-11-30

Owner: Victoria. Design: [docs/reports/correctness-matrix.md](../../../../docs/reports/correctness-matrix.md).

Produced on Victoria's laptop (Windows, CPU only; no model inference) from commit
`959380050c699670574f58d41d3b2ac7c1175331` (see `git-head.txt`) with:

```cmd
.venv\Scripts\python.exe scripts\run_correctness_matrix.py --output-dir run-data\correctness-matrix
```

558 runs: 5/10/20 steps × seeds 33, 34, 35 × 62 cells, requested progress 0.5. The sweep took 1,000 s. The script exited 0: every OutcomeServe exit criterion holds.

| File | Content |
| --- | --- |
| `runs.csv` | One row per run: case, expected and observed behavior, correctness, duplicate effects, unsafe retries, missed/false abstention, continuation after abstention, actual progress, reason |
| `summary.json` | Per-cell aggregation and the exit criteria, computed from `runs.csv` |
| `report.md` | The same tables as markdown |
| `matrix-plan.json` | Every planned case, settings, Python/platform and source hashes, written before the first run |
| `source-snapshot.zip`, `git-head.txt` | The exact sources used |
| `runs.tar.gz` | All 558 run directories unedited: `result.json`, `runtime.sqlite`, `workload.json`, worker/measurement/resource traces and verification for each run |
| `figures/` | RQ1 figure (PDF/PNG), LaTeX table and `figures-data.json`, generated from `runs.csv` |

## Results

| Method | Correct / runs | Duplicate effects | Unsafe retries | Abstained / required | Invalid |
| --- | --- | --- | --- | --- | --- |
| OutcomeServe | 153 / 153 | 0 | 0 | 27 / 27 | 0 |
| Full restart | 9 / 135 | 270 | 270 | 0 / 27 | 0 |
| Naive retry | 72 / 135 | 54 | 54 | 0 / 27 | 0 |
| Transcript checkpoint | 90 / 135 | 36 | 36 | 0 / 27 | 0 |

OutcomeServe has 18 more runs than each baseline: the two crash-during-recovery cells exist only for it.

## Regenerating

The figures and tables come only from `runs.csv`, never from typed numbers:

```cmd
uv run scripts\make_figures.py --output <new-dir> --correctness experiments\cpu\results\20261130-correctness
```

Regenerating gives byte-identical files; compare `figures-data.json` to check. To inspect individual runs, extract `runs.tar.gz` into a scratch directory; never edit the archive.
