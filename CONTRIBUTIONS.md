# Contributions

Each Sunday, add one entry under your name: the files, functions and experiments you finished that week, with PR links (work distribution §10). The final report's contribution table is built from this file, merged PRs and retained experiment records, not from planned ownership.

## Shirley Li

_To be added by Shirley._

## Lordphone Wen

_To be added by Lordphone._

## Victoria Zhu

Owner of RQ1 (correctness) and of the durable state, verification and statistics modules (work distribution §3).

### Week of 11/2

- **PR #7** (merged 11/4): the log/tool transaction prototype, independent oracles, CPU fault comparisons and paired analysis.
  - Durable log and transaction boundaries: `outcomeserve/log/`, `outcomeserve/storage.py`, `outcomeserve/contracts.py`, `schemas/durable-log.schema.json`.
  - Transactional tool service with stable-ID deduplication, stored results, fingerprint mismatch, outcome query and baselines: `outcomeserve/tools/`, `schemas/tool-service.schema.json`.
  - Committed token-prefix reconstruction from durable records (`DurableLog.committed_prefix`).
  - Independent verifiers: protocol (`outcomeserve/verify/__init__.py`, `verify_workload`) and business (`outcomeserve/verify/business.py`, `verify_business`).
  - Scripted CPU workloads and reset: `workloads/`.
  - CPU fault harness and worker at five boundaries, four methods: `experiments/cpu/`, `scripts/run_cpu_experiment.py`, `scripts/run_experiment_matrix.py`.
  - Run-result schema and paired analysis with bootstrap CIs: `schemas/run-result.schema.json`, `analysis/pipeline/`, `scripts/analyze_runs.py`.
  - Tests: `tests/test_transactional_runtime.py`, `tests/test_workloads_and_verifier.py`, `tests/test_experiments.py`, `tests/test_recovery_contracts.py`.
- Review fix in #7: durable abstention and paired run identity.

### Week of 11/16

Both items below were merged in **#15**.

- C6 GPU run-result contract (schema 1.2.0) and main-matrix analysis: `analysis/runresult.py` (`assemble`), `scripts/build_run_result.py`, GPU cells, H/S break-even and outcome counts in `analysis/pipeline/`; `docs/run-result.md`.
- Full RQ1 correctness matrix:
  - mixed workloads with an idempotent write (`set_reorder_level`);
  - an unqueryable external call (`ExternalSupplierAPI`, `notify_supplier`) as the should-abstain case;
  - prefix-state and external-effect checks in both verifiers;
  - decision metrics from the event trace (`outcomeserve/verify/decisions.py`: unsafe retry, false/missed abstention, continuation after abstention);
  - the sweep and exit criteria (`analysis/correctness.py`, `scripts/run_correctness_matrix.py`) and `docs/reports/correctness-matrix.md`.
- Reviews: #11 (recovering runner: measurement events, model-error exit code), #13 (GPU matrix tiers and cut rule).

### Week of 11/23

- Merged in **#15**:
  - report figures and tables from retained results (`analysis/report_data.py`, `scripts/make_figures.py`);
  - model-token protocol verification for real-inference runs (`verify_workload(token_source="model")`, `scripts/verify_run.py`);
  - C6 1.3.0 with task identity;
  - the 5090 hand-off (`docs/gpu-handoff.md`).
- Reviews: #14 (GPU integration, including the append-only durable-log change in my module), #13 confirmation with the record of how its rules were applied, #16 (cost model v2: break-even S must be the whole-task difference).

### Week of 11/30

- Fixes from Lordphone's end-to-end review of #15 (follow-up PR):
  - rerun `attempt` and first-attempt selection;
  - resource-only exclusion;
  - real worker-replacement events;
  - business violations ranked first;
  - Tier 1H as a diagnostic;
  - identity checks in the builder;
  - figure fixes.
- Checked the analysis on a copy of all 497 GPU run directories: every run builds, and every cell has 20 complete pairs once `attempt` and the `method_order` definition are applied.
- **Ran the RQ1 CPU correctness matrix:** 558 runs, all exit criteria pass (OutcomeServe 153/153 correct, 27/27 required abstentions, zero duplicate effects). Evidence and figures: `experiments/cpu/results/20261130-correctness/`. Updated `docs/reports/correctness-matrix.md` and `docs/reports/experiment-results.md`.
- GPU statistics (RQ2/RQ3 support), provisional until the identity fix is merged: `scripts/rebuild_gpu_results.py` (recheck and build a whole batch on a copy, with a test), the generated latency table (`latex_latency_table` in `analysis/report_data.py`, `rq2-latency-table.tex`), and `docs/reports/gpu-statistics.md`. Independently rechecked all 497 GPU runs (all COMPLETED), found the two derived-identity issues (`attempt` missing, `method_order` relative to the partner's kept run) with a patch for `experiments/gpu/derive_identity.py`, and confirmed that the patched pipeline reproduces the analysis byte for byte.
- Final report: RQ1, statistical methods, implementation of my modules and my contribution entry (`docs/final/final-report.tex`), plus the generated GPU table and figure for the RQ2 section.
