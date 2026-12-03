# Full 128-state bank: two bounded allocations

The user authorized a feasible longer-time execution plan and requeue on November 27, with the experiment unchanged. ICE's `ice-gpu` partition has a 16-hour maximum and `coc-ice` limits each job to 960 GPU-minutes / 30,720 CPU-minutes. A single longer H200 allocation is therefore unavailable under the current account.

The execution plan uses **two sequential jobs, each one H200, 32 CPUs, 96 GiB and 12 hours**. Shard 0 contains fixed IDs **67000–67063**; shard 1 contains **67064–67127**. The second depends on successful completion of the first. Invalid dependencies are cancelled by Slurm; there is no automatic retry. Both are submitted together, and the first is held until both submission receipts exist.

The new maximum is **24 GPU-hours**, plus **419 seconds** already consumed by jobs 7244941 and 7353925: **86,819 seconds total**. This is an explicitly authorized resource extension, not compliance with the earlier 16-hour total cap. Each job remains within the actual cluster's per-job limits. Prior failed attempts, fixed checkouts and outputs are retained.

## Experiment retained exactly

All 128 original inspected sources, 32 original candidate slots, 16 paired futures 100–115, snapshot at step 60, six-command prefix, frozen N32 continuation, first-success stopping and step-400 deadline are retained. Order checks remain complete on 67000 and 67064. All 2,288 old selected continuations must match exactly; no repeated execution is pooled. Models, original score/choice locks, ties, early-success denominators, primary and secondary endpoints, bootstrap and numerical tolerances are unchanged. This remains a post-result diagnostic on an inspected cohort, not fresh confirmation. Foresight is a reconstruction; FIERCE-inspired is an adaptation.

The original simulator, per-source collector, overlap pipeline, inference batching (4+12), scientific auditor and statistical implementation are byte-identical to revision `bab9f974dabdf1b651576cb5a58f5ff5ab30669c`. The new wrapper only assigns fixed source IDs to jobs and assembles their records. The new config's entire scientific content is required to equal the previous frozen config; only resource/history fields and explicit execution-plan metadata differ.

## Measured feasibility and safeguards

Reapplying all eight preserved CUDA engineering timing samples to each 64-state half, including its one complete reverse-order bank, gives **30,213.45 seconds / 8h23m33s per half**. This retains the maximum timing, full-horizon normalization, per-source cold/setup allowance, **15% margin**, **30-minute audit reserve**, and **five-minute stop reserve**. With ten minutes allowed for setup, each 12-hour allocation has another **3h26m** of room beyond that conservative projection. Combined planning estimate: approximately **17 hours of allocated runtime**, plus queue delays between allocations and local verification. This is an extrapolation, not an observed completion time.

Each actual node repeats both excluded engineering sources and exact serial/native/reverse/old-future checks. Its own measured 64-source gate must pass before its scientific collection. Every assigned ID is required, and the combined audit requires all 128 exactly once. A failed gate or replay check stops with records preserved; no source removal or tolerance/margin relaxation is permitted.

Inputs are staged once and verified by hash in both allocations. Relative internal links retain a portable shared input bank and combined view; both original shards are kept. Initial storage gate requires 10.125 GiB and 8,256 inodes free. Each shard requires 4 GiB / 3,000 output inodes, plus 128 MiB / 256 metadata inodes and the original 2 GiB / 2,000 reserve. Live reserve checks remain enabled. Public environments/caches stay node-temporary. No cleanup of existing artifacts is planned.

## Validation and completion

- 30 focused tests, including original collector/statistics and pipeline checks, fixed disjoint source coverage, source/order preservation, budget accounting, storage gates, incomplete-cohort rejection and portable assembly.
- 11 original collector/statistics regressions.
- Both new precollection audit paths passed against preserved real excluded-source traces, using explicitly synthetic scheduling metadata. This fixture is a software check, not a new allocation or scientific result.
- No simulator changes require a new local physics run. Full 16-lane CUDA replay remains mandatory in **both** new allocations.

Shard 0 completion only means 64 complete source records and an independent artifact/engineering check. Shard 1 verifies that handoff, collects the other 64, then assembles an internal linked view and runs the **unchanged original full scientific audit**, preceded by independent checks of both shards, both frozen code archives, both timing gates and source assignments. Completion requires the root workflow state `complete`, all 128 IDs and both scientific/execution verification receipts.

Download the entire new root into a new ignored local directory, preserving its **relative internal symlinks** (`rsync -a`; all targets must resolve inside that downloaded root). Preserve both Slurm submission/status records separately. Run, from DML with the pinned reference Python and one BLAS/OpenMP thread:

```text
PYTHONPATH=src:scripts <reference-python> scripts/audit_visual_fullbank_shards.py \
  --run <downloaded-root> \
  --parent runs/visual-baselines-fresh-2026-11-21-cluster \
  --bundle runs/visual-baselines-fresh-2026-11-21-inputs \
  --report reports/visual-fullbank-2026-11-27/verified
```

Only after that passes, report primary/secondary source-level intervals, all frozen arms, uniform and hindsight diagnostics, rescues/losses, conditional concordance/ties and split repeatability. Preserve all prior findings and interpret headroom carefully: privileged cross-evaluation is finite-label selection, not a true oracle. No follow-up scientific experiment is authorized by this execution plan.

## Submitted November 27 at 12:42 Eastern

**Jobs 7386071 and 7386072** are submitted from fixed revision `65a4be43ff5a17eb753389287a02ee81034bbfc9`; protocol SHA256 `8ad7212dac7e33eb9c2f39490a66c447528a0760393bdd82c7ddac1e102b22d0`. Job 7386071 was released after both were accepted. Job 7386072 has an `afterok:7386071` dependency and automatic cancellation if that dependency fails. Both are pending with zero allocation time; initial actual job records have no start estimate. A test-only probe suggested November 29 at 21:33 Eastern, which is not a reservation. Plan roughly 17 hours of allocated runtime plus queue gaps and local verification; actual node throughput will refine this.

All 489 bundle files, all 128 frozen source locks and parent receipts, and twelve old engineering files passed remote checks. Storage at submission: **20.75 GiB / 10,152 free inodes**; no cleanup. [Submission receipt](submission.json), [scheduler confirmation](status-after-submission.json), [continuation](continuation.json). Neither earlier fixed checkout was modified.

At **12:44 Eastern**, actual job records still show **7386071 pending for priority** and **7386072 pending for dependency**, without start estimates. The local submission receipt matches the remote receipt byte-for-byte, and the compute checkout remains fixed at the submitted revision. [Latest status](status-latest.json).

At **00:45 Eastern November 28**, both jobs remain pending and no output directory exists (**0/128 sources**). The actual first job now has a tentative start estimate of **November 28 at 12:20 Eastern**, superseding the earlier test-only Sunday estimate. The second remains dependent on the first. This is a scheduler estimate, not an actual start or reservation; its displayed November 29 at 00:20 end is the first allocation's cutoff, not completion of all 128. The approximately 17-hour combined execution estimate still requires actual node measurements and excludes queue gaps/local verification. [Status receipt](status-202611280045.json).

## First 64 states complete and preserved — November 28, 16:54 Eastern check

Job **7386071** started **10:31:57** and completed successfully at **13:17:52 Eastern**, taking **2h45m55s**. All **64/64** assigned IDs 67000–67063 are complete. CUDA exact replay, timing/storage gates, original-overlap comparisons and the node's source/file integrity audit passed. The first-half timing gate projected 6h39m58s; the actual complete allocation took substantially less than that conservative bound. No source or check was removed.

Downloaded the completed half (about 921 MB), shared inputs and submission/Slurm receipts to `runs/visual-fullbank-2026-11-27-cluster`, preserving relative links. Remote checksum comparison found no differences. The independent local first-half artifact/engineering audit passed, including 96 exact serial-reference continuations, all 64 completed source records and their file hashes. **This is 64/128 complete, not a completed scientific experiment:** full-cohort statistics and the unchanged all 128 scientific audit remain pending. [Local first-half verification](shard0-local-verification.json).

Job **7386072** is now eligible and **pending for priority**, with its dependency satisfied but no assigned start estimate. Actual first-half runtime suggests the second could take a few hours on similar hardware/workload; its own mandatory engineering/timing checks and combined audit remain, so no firm completion time is available. The default SSH socket expired; the already authenticated VLM shared socket worked without a new login. Project storage remains sufficient at approximately 19.1 GiB and 7,049 free inodes. No jobs or frozen checkout were modified. [Scheduler/log snapshot](status-202611281654.json).

At **23:38 Eastern November 29**, the default shared connection works again. The first half remains complete and preserved; the second has not started (**64/128 total**). Actual job 7386072 now has a tentative start of **Monday November 30 at 06:10 Eastern**, pending for priority with no remaining dependency. Its displayed 18:10 end is the 12-hour allocation cutoff, not a result ETA. If that start holds and runtime resembles the first half's 2h45m55s, collection could finish Monday morning, followed by combined and local verification; actual node checks may revise this. No execution failure is reported and no job/protocol change was made. [Status receipt](status-202611292338.json).

## Complete and independently verified — December 1, 2026

Job **7386072** completed successfully at **08:29:40 Eastern** after **2h47m13s**, bringing the experiment to **128/128 states**. The node and independent local full audits passed: 65,536 continuations, 10,600,351 trace steps, all 2,288 previous-future traces and both complete reverse-order checks. Downloaded all records to `runs/visual-fullbank-2026-11-27-cluster`; checksum comparison is identical and all internal links remain local. A separate recomputation passed every reported secondary statistic and denominator.

Native Mulligan success is **80.86%**, Foresight reconstruction **80.47%**, FIERCE-inspired adaptation **79.39%**, and uniform expected **80.24%**. The privileged opposite-half selector reaches **81.74%**, giving the primary **+0.88 pp [−0.20, +2.20]** over native. In the finite bank, 89 states succeed for every candidate/future and 12 fail for every candidate/future; **27/128 show candidate outcome variation**. This supports limited observed average selection benefit for this intervention, while leaving multiple mechanisms unresolved. It does not establish a general failure-detector ranking or prove no action headroom.

[Verified interpretation and full comparison](INTERPRETATION.md), [all-arm table](verified/RESULTS.md), [scientific audit](verified/verification.json), [execution audit](verified/shard-verification.json), [secondary verification](secondary-verification.json). No follow-up experiment was launched. At the 10:27 Eastern status check, VLM05 remained pending for priority without an ETA and VLM06 remained dependent on it; no VLM job was changed in this check.
