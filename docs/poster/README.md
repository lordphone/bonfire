# Poster

[poster.pdf](poster.pdf) is the 36 × 42 in final poster. Its QR code links to this repository.

## Rebuild

`make_figures.py` draws `figs/*.svg` from `data.json` (matplotlib, segno, Times New Roman). `make_poster.py` writes `poster.html`, and `build.sh` prints it to `poster.pdf` with headless Google Chrome:

```bash
PYTHON=<python with matplotlib and segno> ./build.sh
```

## Data

`data.json` holds only numbers copied from the results:

- RQ1 counts: `experiments/cpu/results/20261130-correctness/`
- RQ2 and RQ3 (ΔT, S, H, q*): `experiments/gpu/analysis/20261122-rtx5090/gpu-matrix.json` and `selected-runs.csv`
- RQ2 (c) example pair (16K, 90%, seed 6): `rq2_trace` in `docs/final/figures/report-figures-data.json`, the pair the report's recovery-trace figure shows
- Cost model: `experiments/gpu/analysis/20261122-rtx5090/costmodel/costmodel.md`

Regenerate the poster if any of these change.
