# Paired supervision pilot execution

The user authorized this pilot on October 29, following the [matched supervision plan](../paired-supervision-pilot-plan-2026-10-29.md). The primary comparison is **P minus B in fresh source-averaged success**: BCE plus an action-difference loss versus BCE on identical branch data. F is the frozen detector and N uses nominal training labels with the same development selection rule. No uncertainty gate or adaptive search is added.

## Protocol and data

The machine-readable protocol is [configs/paired_supervision_2026-10-29.json](../../configs/paired_supervision_2026-10-29.json). The task, policy, normalization, causal history, decision at step 40, eight-command x-correction envelope and step-400 deadline remain fixed.

| Role | Source seeds | Count | Corrections | Independent future streams |
|---|---|---:|---:|---:|
| Execution checks | 27990–27991 | 2 | Replay and RNG checks | 200, 201 |
| Adaptation | 28000–28127 | 128 | 5 | 100–107 |
| Model selection | 28200–28231 | 32 | 5 | 100–107 |
| Fresh test | 28300–28363 | 64 | 5 | 100–107 |

The nominal, negative full/half and positive half/full corrections are all points on the same prescribed map. Every eligible source receives all 40 branch continuations. Future streams are shared across its corrections and independent across repetitions. Early successes before step 40 remain in whole-cohort utility with the same successful outcome for all methods; they are excluded from conditional action metrics. No source is selected or replaced based on its outcomes.

The allocation audit checked 3,019 prior episode/source/protocol records and found no collisions. The original three temporal checkpoint hashes match their natural-training freeze. The main experiment has 8,960 planned branch continuations; preflight and reversed-order checks are additional. Completed source groups and model fits are reusable only under unchanged hashes. Test collection follows frozen model and selection receipts, and choices precede their test outcomes.

## Implementation and verification

All 142 software tests pass, including 15 new checks of loss directions, repeated-label weighting, causal feature construction, epoch-zero selection, matched training schedules, frozen checkpoint integrity, complete fit receipts, disjoint split-half evaluation and source-cluster statistics. Four supervisor tests initially lacked permission to inspect their own processes; they passed with that permission. The engineering simulator checks are recorded separately below and in their receipt when complete.

The local engineering run uses the two allocated preflight sources and the first training source solely to check execution and collection. Its outcomes do not tune the protocol or select models and will not be pooled into the cluster data. The cluster reruns its own preflight on the actual execution platform. All final adaptation, selection and test data are collected on that platform.

## Resources and storage

Cluster scheduling probes initially predicted the same morning start for 4, 16 and 32 CPUs. The final 32-CPU, 64-GiB probe predicted approximately 05:41 Eastern on October 30; this is a scheduler estimate, not an allocation guarantee. One 32-CPU job avoids repeating environment setup and should finish the fixed work sooner once allocated. A four-hour wall limit includes setup, throughput checks, learning and audit. No GPU is requested, and unrelated jobs are unchanged.

The shared project filesystem has roughly 1 GiB and home roughly 1.7 GiB of quota headroom at preparation. The environment will be disposable on the compute node. Outputs remain under home. Every branch retains its complete observation/action sequence, success outcome, policy draw keys, controller checks and hashes. Full simulator-state traces are retained for both preflight sources and the first source of each scientific split; all other branches retain their simulator-trace digest. Full eligible source snapshots remain saved. The compact observation/action files project to approximately 230 MiB from measured existing trajectories, before metadata, snapshots and audit traces. This storage adaptation changes no action, model input, outcome or statistical comparison. No earlier files are deleted.

The job rechecks at least 1 GiB of home headroom before setup, verifies its fixed source revision, and measures actual cluster throughput on the first adaptation source. If the conservative runtime estimate does not fit, it stops with that source preserved rather than shrinking the cohort. The supervisor bounds the process group by the remaining Slurm budget.

## Result contract

The run must include all allocated IDs and complete all eligible branch groups. Evaluation recomputes frozen scores, verifies raw file hashes, scored/executed commands and reverse-order replay, then reports all planned methods, rescues, lost successes, source-level paired intervals, action-difference errors, per-member behavior and empirical concordance. Constant and uniform controls use the same outcome bank. Split-half simulator selection is diagnostic and uses disjoint selection/evaluation futures; realized hindsight remains optimistic.

No positive result is required. The 64 independent test sources, rather than 512 nested futures, determine the primary sampling unit. P versus B isolates the added objective; other contrasts do not establish equal-cost data efficiency or cross-task generalization.

## Records

- [Allocation check](allocation-check.json)
- [Initial model provenance](initial-models.json) and [cluster asset verification](asset-check.json)
- [Software checks](software-checks.json)
- [Simulator engineering checks](engineering-checks.json)
- [Launch receipt](launch.json) and [continuation record](continuation.json)
- Final cluster outputs: `workflow_status.json`, `supervisor_status.json`, `throughput.json`, `development_reliability.json`, `frozen_models.json`, `selection.json`, and `evaluation/`.

Status: software and simulator engineering checks passed. Two exact-replay sources and one complete 40-branch training source, including five reverse-order checks, passed locally (53 terminal executions). The final per-source retry ceiling is 48, keeping the cluster worst case plus these local checks under 11,000 executions. This resource-only tightening does not change actions, loss, data allocation or outcomes; the checked engineering source is archived. Cluster submission and actual start are recorded below.

## Actual launch

Job **6667825** started on ICE at **20:19:35 Eastern on October 29**, 16 seconds after submission. The earlier morning scheduling forecasts were superseded by this actual allocation. It is running on `atl1-1-01-002-36-0` with 32 CPUs, 64 GiB and no GPU. Its four-hour hard cutoff is **00:19:35 Eastern on October 30**. Initial audited-result estimate: **22:30–23:30 Eastern tonight**, subject to the first measured cluster throughput check.

The fixed checkout is `/storage/ice1/9/8/yluo432/dml-paired-supervision-2026-10-29` at revision `ef6f20d8b87c1ed04202ee6d1e1d95f9b18db564`. Persistent output is `/home/hice1/yluo432/dml-runs/paired-supervision-2026-10-29`. The completion heartbeat checks status every 30 minutes and updates this record on meaningful transitions. It must preserve negative results, the complete test cohort and the original comparison.

Startup verification: the temporary compute-node environment installed successfully, its dependency check passed, and the workflow entered simulator preflight. Main-data collection follows those checks and the measured throughput gate.

## First collection check

At **20:52 Eastern**, cluster simulator preflight and the throughput gate had passed. The collector marked **35 of 128 training sources complete**, with 32 additional sources in progress; selection and test collection had not started. Mean branch time in the isolated benchmark was 9.79 seconds, and the conservative remaining-work estimate at 20:31 was 6,733 seconds, within the available budget. This is an execution-progress check, not a scientific result or a complete-cohort audit. The initial result window remains reasonable; no protocol or running-source changes were made. See [status receipt](monitor-2026-10-29-2052.json).

## Selection-data collection

At **21:51 Eastern**, all **128 training sources** were marked complete and **22 of 32 selection sources** were complete. The job remained healthy in selection-data collection. Model fitting/freezing and fresh test collection had not started, so no comparative outcome is available. The planned cohort, protocol and running source remain unchanged. See [status receipt](monitor-2026-10-29-2151.json).

## Frozen models and fresh test collection

At **22:21 Eastern**, all **128 training** and **32 selection** sources were marked complete. The nine N/B/P member fits finished under the fixed selection rule, the model freeze was written, and fresh test collection was running (**30 of 64 sources complete** at the snapshot). Copies of the model-freeze and selection receipts were preserved locally during test collection for comparison in the final audit. No partial test outcome or performance conclusion is reported. The job remains healthy within its original budget. See [status receipt](monitor-2026-10-29-2221.json) and [frozen-receipt backup](freeze-during-test/download-receipt.json).

## Completed and independently verified

Job 6667825 completed at **22:41:31 Eastern**, with all 128/32/64 source cohorts and 8,983 cluster terminal executions. The independent local audit passed, including unchanged frozen receipts, exact replay/order checks, model inference and all paired statistics. **P and B chose identically on all 64 test states** and both achieved 60.16%; nominal achieved 61.13%. The added paired loss did not improve selection. The privileged split-half simulator control achieved 72.66%, showing useful distinctions in this action family while leaving learned ranking unresolved. See the [readable final results](RESULTS.md), [independent verification](independent-verification.json), and [comparison figure](cluster-evaluation/comparison.png).
