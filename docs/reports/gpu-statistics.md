# GPU matrix (RQ2/RQ3): paired statistics and review

Owner: Victoria · Plan: work distribution §6 "Main GPU matrix" (pairing, exclusions, confidence intervals, figures) · Rules: [run-result.md](../run-result.md), [gpu-handoff.md](../gpu-handoff.md) §4–5, [decisions.md](../decisions.md)

**Status: provisional (2026-11-30).** The numbers below come from the full pipeline run on a copy of the batch. They become retained evidence once the two identity fixes in §2 are on `main` and the commands in §5 are rerun on the merged batch. The provisional and final runs use the same code, so the numbers should not change; §5 says how to confirm that.

## 1. Inputs and procedure

| Input | Source |
| --- | --- |
| Raw batch | `experiments/gpu/results/20261122-rtx5090/` at `origin/lordphone/gpu-followups` `4a01c86` (497 run directories with derived `identity.json`: pilot, Tiers 1/1H/2/3 and 14 `rejected/` originals) |
| Code | `victoria` `6443e87`, plus `scripts/rebuild_gpu_results.py` and the latency table in `analysis/report_data.py` (this change) |
| Identity fix | `derive_identity.py` with the patch in §2, rerun on a copy of the batch with its derived files removed |

Procedure (gpu-handoff §4, now one command):

1. `scripts/rebuild_gpu_results.py` copies the batch, decompresses each `runtime.sqlite.gz`, rechecks every run independently (`verify_run.py`: business only for restart; model-mode protocol plus business for OutcomeServe) and builds one C6 1.3.0 `result.json` per run into a separate tree. The batch is only read.
2. `scripts/analyze_runs.py --results-root` → `gpu-matrix.json`, `gpu-heatmap.csv`, `outcomes.json`.
3. `scripts/make_figures.py --gpu-results` → heatmap, break-even plot, resource table and latency table; `scripts/make_paper_figures.py --gpu-results --gpu-raw` → completion boxes, normalized time and recovery trace.

**Reproduction check.** Run end to end from a fresh copy (patched `derive_identity.py`, then `rebuild_gpu_results.py`, then `analyze_runs.py`), the analysis is byte-identical to the provisional one. The 3 `pilot-v0/` directories (the superseded first pilot) have no identity; the rebuild lists them in `rebuild-summary.json` and does not use them.

**Recheck result.** All 497 runs pass the independent recheck and build as `COMPLETED`; none is invalid, failed, abstained, a model error or a recovery violation. The matrix analysis uses 480 runs (240 per method) and lists the 3 pilot runs and 14 superseded attempts separately. Every OutcomeServe run also passes the model-mode protocol check, including `PROMPT_TOKENS` (the prompt sent to the replacement worker extends the durable committed prefix).

## 2. Two identity issues in the derived files (for Lordphone)

With the derived `identity.json` files as committed, `analyze_runs.py` stops, which is the intended behavior:

1. **`attempt` is missing.** Reruns and their `rejected/` originals then share attempt 1, and `select_attempts` rejects the duplicate rather than guess.
2. **`method_order` is relative to the partner's kept run.** C6 defines it relative to the partner's *first* execution, the run the analysis pairs with. For 9 pairs whose partner was rerun, both members got `1`, so the pair fails the "positions 1 and 2" check.

Both are derivable from data already in the batch (`rejected/<name>-n` and `run.log`). The patch (`derive_identity-attempt-method-order.patch`, shown below) sets `attempt` (n for `rejected/<name>-n`, the total execution count for the kept run) and compares with the partner's first execution. Rerun on a copy with the derived files removed, it changes exactly the 27 identities of the rerun pairs and gives 20 complete pairs in every cell.

```diff
-    return order
+    return order, seen
...
-    order = execution_order(root)
+    order, executions = execution_order(root)
...
-                method_order = 1 if mine < order[results[partner]["run_id"], 0] else 2
+                # C6: position relative to the partner's FIRST execution, the run the analysis pairs it with.
+                method_order = 1 if mine < order[results[partner]["run_id"], 1] else 2
...
                 "apc": result["apc"], "method_order": method_order,
+                # C6 attempt: rejected/<name>-n is execution n; the kept run is the last execution.
+                "attempt": attempt(run) or executions[result["run_id"]],
```

`derive_identity.py` opens its outputs with `x`, so applying the fix means regenerating the derived files (deleting the 497 `identity.json`/`runner-exit.json` it wrote, then rerunning it). Raw supervisor files are not touched.

**Effect on pairing.** The 14 reruns were made only because GPU resource sampling was incomplete (decisions.md). Under the attempt rule, timing uses the original back-to-back pair; for resource metrics only, those pairs are excluded and listed (`excluded_pairs`), e.g. 18 of 20 pairs for 8K/50%.

## 3. Results

Restart minus OutcomeServe; positive favors OutcomeServe. Mean of 20 paired differences, [95% percentile bootstrap, 2,000 resamples, seed 33]. ΔT is fault to verified completion; S is the same difference over the whole task; H is OutcomeServe's no-fault overhead (Tier 1H, 20 pairs). q\* = H / (H + S) is a point estimate, shown only where S > 0. Generated as `rq2-latency-table.tex`.

| Prefix | Progress | ΔT (s) | S (s) | H (s) | q\* |
| --- | --- | --- | --- | --- | --- |
| 2K | 10% | −0.9 [−1.1, −0.8] | −1.0 [−1.2, −0.9] | 1.6 [1.6, 1.7] | – |
| 2K | 50% | 1.7 [1.6, 1.9] | 1.2 [1.1, 1.4] | 1.6 [1.6, 1.7] | 0.56 |
| 2K | 90% | 5.0 [4.9, 5.1] | 3.8 [3.7, 4.0] | 1.6 [1.6, 1.7] | 0.29 |
| 8K | 10% | −2.8 [−2.9, −2.6] | −3.1 [−3.2, −2.9] | 4.4 [4.2, 4.6] | – |
| 8K | 50% | 3.7 [3.5, 3.8] | 2.3 [2.1, 2.6] | 4.4 [4.2, 4.6] | 0.65 |
| 8K | 90% | 11.0 [10.9, 11.1] | 7.6 [7.4, 7.9] | 4.4 [4.2, 4.6] | 0.37 |
| 16K | 10% | −5.0 [−5.3, −4.8] | −5.6 [−5.8, −5.4] | 7.9 [7.8, 8.1] | – |
| 16K | 50% | 9.2 [9.0, 9.4] | 6.5 [6.3, 6.7] | 7.9 [7.8, 8.1] | 0.55 |
| 16K | 90% | 22.9 [22.7, 23.2] | 17.0 [16.6, 17.4] | 7.9 [7.8, 8.1] | 0.32 |

Resources (restart minus OutcomeServe, same format; `rq2-resource-table.tex`): OutcomeServe uses more process CPU time in 8 of 9 cells (up to 5.3 s at 16K/10%); GPU allocation-seconds follow ΔT (−5.6 to +16.9 s). Peak host RSS and peak GPU memory intervals are wide or straddle zero in most cells.

## 4. Review notes for the RQ2/RQ3 sections

1. **Use these paired means and intervals.** `experiments/gpu/results/20261122-rtx5090/summary.md` gives medians from Lordphone's summarizer; they agree in sign and size but are not the preregistered estimator.
2. **ΔT and S are different endpoints.** S < ΔT in every faulted cell because OutcomeServe pays its durability cost on the steps before the fault too. RQ2 headlines ΔT (primary endpoint); RQ3 break-even must use S (cost model v2, PR #16).
3. **Resume does not pay at 10% progress.** All three 10% cells have negative ΔT and S with intervals excluding zero: OutcomeServe saves little replay but pays per-step logging on the remaining 90%. This is the non-crossover outcome the proposal allowed for; report it as such.
4. **H is far above the 5% target.** H is 25%, 32% and 28% of the fault-free restart task time (6.4, 13.9 and 28.6 s) at 2K/8K/16K. The proposal called 5% provisional; RQ3 should say the target was missed and by how much.
5. **Break-even q\* is 0.29–0.65.** Resume pays off in expectation only if roughly a third (90% progress) to two thirds (50%) of tasks fail once. q\* is a point estimate from H/S under the stated assumptions, not an interval and not a crash rate.
6. **Tier 1H precision diagnostic.** The H interval width at 8K (0.44 s) exceeds 0.25 × the smallest Tier 1 S (threshold 0.31 s), after the one 10-pair extension the rule allows. Report it; it does not change any sign or conclusion.
7. **Memory.** Do not claim peak RSS or GPU-memory differences; the intervals do not support them.
8. **Tails.** p95 values in `gpu-matrix.json` are descriptive (n = 20).
9. **Scope.** One RTX 5090, one fault domain (inference kill during generation), APC off, cold worker start each run. Nothing is pooled with other hardware.

## 5. Making it final

After the fix in §2 is merged:

```bash
python scripts/rebuild_gpu_results.py experiments/gpu/results/20261122-rtx5090 \
    --work run-data/gpu-rechecked --results run-data/gpu-results
python scripts/analyze_runs.py --results-root run-data/gpu-results --output experiments/gpu/analysis/20261122-rtx5090
python scripts/make_figures.py --gpu-results run-data/gpu-results --output experiments/gpu/analysis/20261122-rtx5090/figures
python scripts/make_paper_figures.py --output experiments/gpu/analysis/20261122-rtx5090/paper-figures \
    --correctness experiments/cpu/results/20261130-correctness \
    --gpu-results run-data/gpu-results --gpu-raw run-data/gpu-rechecked
```

The rebuild prints `"outcomes": {"COMPLETED": 497}` with no problems. `gpu-matrix.json` should equal the provisional one byte for byte (the bootstrap seed is fixed). Commit the analysis directory; the rechecked copy and results tree are derived and can be regenerated.

**Done 2026-12-01.** Run in a Linux analysis environment (Python 3.12, matplotlib 3.10.7, clean `git archive` of `victoria` e5f0e47, which includes the identity files of #17): the rebuild gave `"COMPLETED": 497` with no problems, and every file in `experiments/gpu/analysis/20261122-rtx5090/` other than the rendered PDF/PNG figures is byte-identical to the provisional analysis (the figure data JSON and the generated `.tex` tables are identical too).
