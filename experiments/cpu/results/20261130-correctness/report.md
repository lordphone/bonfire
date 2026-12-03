# CPU correctness matrix (RQ1)

Generated from 558 retained runs: steps [5, 10, 20], seeds [33, 34, 35], requested progress 0.5. Every count comes from `runs.csv`; invalid runs are listed, never dropped.

## Exit criteria (OutcomeServe)

- [x] no invalid OutcomeServe runs
- [x] zero duplicate effects for supported (C2) tools
- [x] zero unsafe retry, and abstention whenever an outcome is UNKNOWN
- [x] no continuation after RECOVERY_ABSTAIN
- [x] no false abstention when the outcome is establishable
- [x] repeated crash during recovery preserves the invariants
- [x] every OutcomeServe run correct
- [x] complete declared matrix without duplicate or missing cases
- [x] all declared fault injections valid, including baselines
- Model errors: not applicable: CPU runs use scripted traces without model inference

## Fault step: decrement (non-idempotent, C2)

| Domain | Boundary | Method | Expected | Correct / runs | Runs with duplicates | Duplicate effects | Unsafe retries | Missed abstain | False abstain | Continued after abstain | Invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| runner | DURING_GENERATION | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | restart | complete | 0 / 9 | 9 | 18 | 18 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | restart | complete | 0 / 9 | 9 | 18 | 18 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | restart | complete | 0 / 9 | 9 | 27 | 27 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | naive_retry | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | transcript_checkpoint | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | restart | complete | 0 / 9 | 9 | 21 | 21 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | naive_retry | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_RECOVERY | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | restart | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | naive_retry | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | transcript_checkpoint | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |

## Fault step: set_reorder_level (idempotent, C2)

| Domain | Boundary | Method | Expected | Correct / runs | Runs with duplicates | Duplicate effects | Unsafe retries | Missed abstain | False abstain | Continued after abstain | Invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| runner | DURING_GENERATION | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | restart | complete | 0 / 9 | 9 | 21 | 21 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | restart | complete | 0 / 9 | 9 | 21 | 21 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | restart | complete | 0 / 9 | 9 | 21 | 21 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | restart | complete | 0 / 9 | 9 | 21 | 21 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_RECOVERY | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | restart | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Fault step: notify_supplier (non-idempotent, unqueryable)

| Domain | Boundary | Method | Expected | Correct / runs | Runs with duplicates | Duplicate effects | Unsafe retries | Missed abstain | False abstain | Continued after abstain | Invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| runner | DURING_GENERATION | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | restart | complete | 0 / 9 | 9 | 18 | 18 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | naive_retry | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | DURING_GENERATION | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | outcomeserve | abstain | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | restart | abstain | 0 / 9 | 9 | 18 | 18 | 9 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | naive_retry | abstain | 0 / 9 | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| runner | PRE_DISPATCH | transcript_checkpoint | abstain | 0 / 9 | 0 | 0 | 0 | 9 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | outcomeserve | abstain | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | restart | abstain | 0 / 9 | 9 | 27 | 27 | 9 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | naive_retry | abstain | 0 / 9 | 9 | 9 | 9 | 9 | 0 | 0 | 0 |
| runner | POST_TOOL_COMMIT_PRE_RESULT_LOG | transcript_checkpoint | abstain | 0 / 9 | 9 | 9 | 9 | 9 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | outcomeserve | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | restart | complete | 0 / 9 | 9 | 21 | 21 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | naive_retry | complete | 0 / 9 | 9 | 9 | 9 | 0 | 0 | 0 | 0 |
| runner | POST_CONTEXT_COMMIT | transcript_checkpoint | complete | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | outcomeserve | abstain | 9 / 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | restart | abstain | 0 / 9 | 9 | 9 | 9 | 9 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | naive_retry | abstain | 0 / 9 | 9 | 9 | 9 | 9 | 0 | 0 | 0 |
| tool_response | POST_TOOL_COMMIT_PRE_RESULT_LOG | transcript_checkpoint | abstain | 0 / 9 | 9 | 9 | 9 | 9 | 0 | 0 | 0 |

## Definitions

- *Correct*: the run behaved as the case requires (complete and verified, or abstain when an unqueryable call's outcome is unknown) with no duplicate effect, no unsafe retry, no effect after an abstention, and state consistent with the executed steps.
- *Unsafe retry*: a resubmission of a non-idempotent step after an earlier submission, without an authoritative NOT_COMMITTED in between (from worker events, not the final snapshot).
- *Missed abstain*: the case requires abstention but the runner continued, whether or not a duplicate resulted.
