<!-- Generated 2026-12-01 with cost model v2 as corrected in #16 (277d1b5): python -m analysis.costmodel --spike experiments/spike/results/20261103-rtx5090 --matrix experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv --out experiments/gpu/analysis/20261122-rtx5090/costmodel. Same 480 first-attempt runs as gpu-matrix.json (selected by scripts/export_selected_runs.py). -->
# Cost model v2

Spike: `experiments/spike/results/20261103-rtx5090`. Matrix: `experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv`.

## Recovery prediction vs spike

| Cell | Basis | Measured (s) | Predicted (s) | Error |
| --- | --- | --- | --- | --- |
| inference kill, APC off | fixed costs in-cell; startup from coldstart | 21.6571 | 21.4544 | -0.9% |
| runner kill, APC off | fixed costs in-cell | 0.6326 | 0.6324 | -0.0% |
| runner kill, APC on | held out: fixed costs from the APC-off cell | 0.0806 | 0.0786 | -2.5% |

Logging cost fitted to the fault-free cells: 19.1 ms per step + 21.9 µs per committed-prefix token.

## Model vs RTX 5090 matrix

All differences are restart − OutcomeServe, means of paired seeds, in seconds. ΔT is fault → verified; S is the whole task (start → verified) and is the one break-even uses.

| Cell | Pairs | Measured ΔT | v1 ΔT | v2 ΔT | Measured S | v2 S | Logging before fault, measured / v2 | Fault → first token, measured / v2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p2k-f10 | 20 | -0.93 | 0.47 | -1.04 | -1.04 | -1.17 | 0.11 / 0.13 | 20.21 / 20.56 |
| p2k-f50 | 20 | 1.71 | 2.89 | 1.98 | 1.24 | 1.25 | 0.48 / 0.73 | 19.83 / 20.59 |
| p2k-f90 | 20 | 5.01 | 5.58 | 5.39 | 3.83 | 3.94 | 1.19 / 1.45 | 20.28 / 20.63 |
| p8k-f10 | 20 | -2.77 | 0.86 | -3.07 | -3.06 | -3.48 | 0.29 / 0.40 | 20.57 / 20.92 |
| p8k-f50 | 20 | 3.67 | 6.33 | 4.07 | 2.33 | 1.99 | 1.33 / 2.08 | 20.28 / 20.97 |
| p8k-f90 | 20 | 11.01 | 12.16 | 11.69 | 7.64 | 7.82 | 3.38 / 3.87 | 20.59 / 21.01 |
| p16k-f10 | 20 | -5.05 | 1.56 | -5.60 | -5.60 | -6.37 | 0.56 / 0.76 | 21.23 / 21.57 |
| p16k-f50 | 20 | 9.21 | 12.48 | 8.43 | 6.52 | 4.55 | 2.69 / 3.88 | 20.85 / 21.63 |
| p16k-f90 | 20 | 22.93 | 23.86 | 23.04 | 17.01 | 15.93 | 5.92 / 7.10 | 21.35 / 21.69 |

Mean absolute error: ΔT v1 2.38, v2 0.40; S v2 0.56; logging before the fault 0.50.

| Prefix | Measured H | Fitted H | H predicted without this prefix |
| --- | --- | --- | --- |
| 2048 | 1.60 | 1.64 | 1.80 (+12.5%) |
| 8192 | 4.41 | 4.34 | 4.30 (-2.6%) |
| 16384 | 7.89 | 7.93 | 8.16 (+3.4%) |

## Measured break-even (point estimates)

| Cell | H | S (whole task) | q = H / (H + S) |
| --- | --- | --- | --- |
| p2k-f10 | 1.60 | -1.04 | — |
| p2k-f50 | 1.60 | 1.24 | 0.56 |
| p2k-f90 | 1.60 | 3.83 | 0.29 |
| p8k-f10 | 4.41 | -3.06 | — |
| p8k-f50 | 4.41 | 2.33 | 0.65 |
| p8k-f90 | 4.41 | 7.64 | 0.37 |
| p16k-f10 | 7.89 | -5.60 | — |
| p16k-f50 | 7.89 | 6.52 | 0.55 |
| p16k-f90 | 7.89 | 17.01 | 0.32 |

## Model prediction: inference, APC off

| Prefix | Progress | ΔT | S | H (model) | Break-even q |
| --- | --- | --- | --- | --- | --- |
| 2048 | 10% | -1.04 | -1.17 | 1.64 | — |
| 2048 | 50% | 1.98 | 1.25 | 1.64 | 0.57 |
| 2048 | 90% | 5.39 | 3.94 | 1.64 | 0.29 |
| 8192 | 10% | -3.07 | -3.48 | 4.34 | — |
| 8192 | 50% | 4.07 | 1.99 | 4.34 | 0.69 |
| 8192 | 90% | 11.69 | 7.82 | 4.34 | 0.36 |
| 16384 | 10% | -5.60 | -6.37 | 7.93 | — |
| 16384 | 50% | 8.43 | 4.55 | 7.93 | 0.64 |
| 16384 | 90% | 23.04 | 15.93 | 7.93 | 0.33 |

## Model prediction: runner, APC off

| Prefix | Progress | ΔT | S | H (model) | Break-even q |
| --- | --- | --- | --- | --- | --- |
| 2048 | 10% | -1.04 | -1.17 | 1.64 | — |
| 2048 | 50% | 1.98 | 1.25 | 1.64 | 0.57 |
| 2048 | 90% | 5.39 | 3.94 | 1.64 | 0.29 |
| 8192 | 10% | -3.07 | -3.48 | 4.34 | — |
| 8192 | 50% | 4.07 | 1.99 | 4.34 | 0.69 |
| 8192 | 90% | 11.69 | 7.82 | 4.34 | 0.36 |
| 16384 | 10% | -5.60 | -6.37 | 7.93 | — |
| 16384 | 50% | 8.43 | 4.55 | 7.93 | 0.64 |
| 16384 | 90% | 23.04 | 15.94 | 7.93 | 0.33 |

## Model prediction: runner, APC on

| Prefix | Progress | ΔT | S | H (model) | Break-even q |
| --- | --- | --- | --- | --- | --- |
| 2048 | 10% | -1.04 | -1.17 | 1.64 | — |
| 2048 | 50% | 1.21 | 0.48 | 1.64 | 0.77 |
| 2048 | 90% | 3.60 | 2.15 | 1.64 | 0.43 |
| 8192 | 10% | -3.07 | -3.47 | 4.34 | — |
| 8192 | 50% | 0.50 | -1.58 | 4.34 | — |
| 8192 | 90% | 4.20 | 0.33 | 4.34 | 0.93 |
| 16384 | 10% | -5.60 | -6.36 | 7.93 | — |
| 16384 | 50% | -0.24 | -4.12 | 7.93 | — |
| 16384 | 90% | 5.24 | -1.86 | 7.93 | — |

## Hypothetical, not measured: log only each step's new tokens (inference, APC off)

| Prefix | Progress | ΔT | S | H (model) | Break-even q |
| --- | --- | --- | --- | --- | --- |
| 2048 | 10% | 0.09 | 0.05 | 0.42 | 0.89 |
| 2048 | 50% | 2.68 | 2.47 | 0.42 | 0.14 |
| 2048 | 90% | 5.54 | 5.17 | 0.42 | 0.07 |
| 8192 | 10% | 0.49 | 0.44 | 0.42 | 0.48 |
| 8192 | 50% | 6.12 | 5.91 | 0.42 | 0.07 |
| 8192 | 90% | 12.11 | 11.74 | 0.42 | 0.03 |
| 16384 | 10% | 1.19 | 1.15 | 0.42 | 0.27 |
| 16384 | 50% | 12.27 | 12.06 | 0.42 | 0.03 |
| 16384 | 90% | 23.82 | 23.45 | 0.42 | 0.02 |
