<!-- Generated 2026-12-01 by: python scripts/export_selected_runs.py run-data/gpu-results experiments/gpu/results/20261122-rtx5090 --output experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv; then python -m analysis.costmodel --spike experiments/spike/results/20261103-rtx5090 --matrix experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv --out experiments/gpu/analysis/20261122-rtx5090/costmodel. Same 480 first-attempt runs as gpu-matrix.json. -->
# Cost model v2

Spike: `experiments/spike/results/20261103-rtx5090`. Matrix: `experiments/gpu/analysis/20261122-rtx5090/selected-runs.csv`.

## Recovery prediction vs spike

| Cell | Basis | Measured (s) | Predicted (s) | Error |
| --- | --- | --- | --- | --- |
| inference kill, APC off | fixed costs in-cell; startup from coldstart | 21.6571 | 21.4544 | -0.9% |
| runner kill, APC off | fixed costs in-cell | 0.6326 | 0.6324 | -0.0% |
| runner kill, APC on | held out: fixed costs from the APC-off cell | 0.0806 | 0.0786 | -2.5% |

Logging cost fitted to the fault-free cells: 19.1 ms per step + 21.9 µs per committed-prefix token.

## Prediction vs RTX 5090 matrix

S = restart − OutcomeServe, fault → verified; mean of paired seeds. v1 lets the steps after the fault cancel; v2 charges OutcomeServe its logging on them.

| Cell | Pairs | Measured S | v1 S | v2 S | v2 logging after fault | Measured / predicted fault → first token |
| --- | --- | --- | --- | --- | --- | --- |
| p2k-f10 | 20 | -0.93 | 0.47 | -1.04 | 1.51 | 20.21 / 20.56 |
| p2k-f50 | 20 | 1.71 | 2.89 | 1.98 | 0.91 | 19.83 / 20.59 |
| p2k-f90 | 20 | 5.01 | 5.58 | 5.39 | 0.20 | 20.28 / 20.63 |
| p8k-f10 | 20 | -2.77 | 0.86 | -3.07 | 3.93 | 20.57 / 20.92 |
| p8k-f50 | 20 | 3.67 | 6.33 | 4.07 | 2.25 | 20.28 / 20.97 |
| p8k-f90 | 20 | 11.01 | 12.16 | 11.69 | 0.46 | 20.59 / 21.01 |
| p16k-f10 | 20 | -5.05 | 1.56 | -5.60 | 7.17 | 21.23 / 21.57 |
| p16k-f50 | 20 | 9.21 | 12.48 | 8.43 | 4.05 | 20.85 / 21.63 |
| p16k-f90 | 20 | 22.93 | 23.86 | 23.04 | 0.82 | 21.35 / 21.69 |

Mean absolute error of S: v1 2.38 s, v2 0.40 s.

| Prefix | Measured H | Predicted H (fit without this prefix) |
| --- | --- | --- |
| 2048 | 1.60 | 1.80 |
| 8192 | 4.41 | 4.30 |
| 16384 | 7.89 | 8.16 |

## Model prediction: inference, APC off

| Prefix | Progress | S (s) | H (s) | Break-even q |
| --- | --- | --- | --- | --- |
| 2048 | 10% | -1.041 | 1.643 | — |
| 2048 | 50% | 1.983 | 1.643 | 0.453 |
| 2048 | 90% | 5.389 | 1.643 | 0.234 |
| 8192 | 10% | -3.074 | 4.336 | — |
| 8192 | 50% | 4.071 | 4.336 | 0.516 |
| 8192 | 90% | 11.692 | 4.336 | 0.271 |
| 16384 | 10% | -5.604 | 7.927 | — |
| 16384 | 50% | 8.428 | 7.927 | 0.485 |
| 16384 | 90% | 23.038 | 7.927 | 0.256 |

## Model prediction: runner, APC off

| Prefix | Progress | S (s) | H (s) | Break-even q |
| --- | --- | --- | --- | --- |
| 2048 | 10% | -1.041 | 1.643 | — |
| 2048 | 50% | 1.983 | 1.643 | 0.453 |
| 2048 | 90% | 5.389 | 1.643 | 0.234 |
| 8192 | 10% | -3.074 | 4.336 | — |
| 8192 | 50% | 4.071 | 4.336 | 0.516 |
| 8192 | 90% | 11.692 | 4.336 | 0.271 |
| 16384 | 10% | -5.604 | 7.927 | — |
| 16384 | 50% | 8.428 | 7.927 | 0.485 |
| 16384 | 90% | 23.039 | 7.927 | 0.256 |

## Model prediction: runner, APC on

| Prefix | Progress | S (s) | H (s) | Break-even q |
| --- | --- | --- | --- | --- |
| 2048 | 10% | -1.037 | 1.643 | — |
| 2048 | 50% | 1.214 | 1.643 | 0.575 |
| 2048 | 90% | 3.599 | 1.643 | 0.313 |
| 8192 | 10% | -3.069 | 4.336 | — |
| 8192 | 50% | 0.499 | 4.336 | 0.897 |
| 8192 | 90% | 4.204 | 4.336 | 0.508 |
| 16384 | 10% | -5.597 | 7.927 | — |
| 16384 | 50% | -0.239 | 7.927 | — |
| 16384 | 90% | 5.239 | 7.927 | 0.602 |
