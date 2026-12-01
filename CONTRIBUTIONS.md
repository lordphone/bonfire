# Contributions

Each Sunday, add one entry under your name: the files, functions and experiments you finished that week, with PR links (work distribution §10). The final report's contribution table is built from this file, merged PRs and retained experiment records, not from planned ownership.

## Shirley Li

_To be added by Shirley._

## Lordphone Wen

Owner of the GPU platform, worker lifecycle and fault-injection experiments, and RQ2 (work distribution §3).

### Week of 10/26

- **PR #6** (closed): proposed the PSC H100 as the primary platform with `max_model_len` 32768, plus an H100 spike Slurm job (`lordphone/spike-job`). Superseded by the move to the local RTX 5090 in #8.

### Week of 11/2

- **PR #8** (merged 11/12): Week 1 spike on the local RTX 5090.
  - Cold start, prefill (2K / 8K / 16K, APC off and on), decode, and recovery after an inference-process kill and a runner kill (APC off and on), with 2,630 schema-valid telemetry events: `experiments/spike/`, `experiments/spike/report.md`.
  - Moved the GPU platform to the 5090 and documented the locked environment: `docs/infrastructure/environment.md`.
  - Midterm RQ2 section and recovery figure: `docs/midterm/`.
  - Review fixes: removed a harness wait from the inference-recovery interval, corrected claims, labelled the 86 s empty-JIT cold start as n=1.

### Week of 11/16

- **PR #14** (merged 11/26): GPU integration and the main matrix on the RTX 5090.
  - Supervisor and matrix automation: `experiments/gpu/matrix.py`, `scripts/run_gpu_matrix.py` (pilot, tiers, resume, `--rerun-failed`), `scripts/gpu_container.sh`, `experiments/gpu/summarize.py`, `docs/infrastructure/gpu-matrix.md`.
  - Runner on the real worker: per-step constrained generation (structured outputs), shorter instruction (makes the 2K cell possible), `MODEL_ERROR` / exit 5, runner events through `Measurements` on the supervisor's clock.
  - Durable log: schema-check only new records (the full re-validation had doubled the fault-free task time at 8K).
  - Ran the integrated pilot gate (passed 11/22) and the full preregistered matrix: Tiers 1, 1H (extended to 20 pairs), 2 and 3, 480 runs plus 14 resource-sampling reruns, all verified with zero duplicate effects: `experiments/gpu/results/20261122-rtx5090/`.
- Confirmed #13 (GPU matrix tiers and cut rule) for execution.

### Week of 11/23

- Review fixes in **#14**: append-only trigger on `log_records`, and offline model-mode verification of every OutcomeServe log (`experiments/gpu/verify_logs.py`, 249/249 pass).
- **PR #17** (opened 11/29): C6 identity files for all 497 run directories (`experiments/gpu/derive_identity.py`), model errors narrowed to malformed or wrong calls (`MalformedCall`), and the `docs/decisions.md` record of how the tier rules were applied.
- Reviews: #15 (end-to-end run of the analysis pipeline on the GPU data), #16 (cost model v2: break-even must use whole-task S).

### Week of 11/30

- **PR #17** revisions: `attempt` and `method_order` relative to the partner's first attempt (for #18), and the corrected 1H metric and rerun pairing in the decisions addendum.
- Review: #18.
- Final report: Sections 4.2 (worker lifecycle, fault injection and telemetry) and 5.2 (RQ2), the RQ2 findings and limitations, and my contribution paragraph.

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
