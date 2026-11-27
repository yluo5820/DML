# Full 128-state bank: authorized execution retry, November 26

The user explicitly authorized repairing runtime profiling, finding a feasible plan for **all 128 sources**, and requeueing. This is attempt 2 of the November 22 diagnostic, not a new scientific experiment. The failed first attempt and its exact 207 GPU-seconds remain preserved. No scientific bank was collected in that attempt.

## What changes

Two independent groups of 16 simulator processes now overlap CPU stepping with one shared frozen GPU policy. Each candidate still has its own original 16 futures; native inference remains **4 + 12**, with identical observations, seeds, six commands, first-success stopping and deadline 400. Candidates are paired in fixed slot order; reversed-order checks remain complete on 67000 and 67064. No batches are merged and no outcomes influence scheduling or source inclusion.

The first step's startup work is explicitly measured once after each excluded-source reset and charged to actual elapsed allocation time. The gate additionally reserves one such first-step cost per scientific source; it never assumes reset-associated cost vanishes. It is not extrapolated to every remaining chunk. Both excluded sources 66990–66991 then execute four predeclared pairs each: `(0,1), (native,0), (0,native), (1,0)`. Every pair, including repeats, contributes to the gate. Each saved action/state trace must exactly match the old serial CUDA engineering record, as well as the prior four-future record where available. All 70 asset hashes, whole model XML identity and native policy checks remain mandatory.

For each measured pair, `(wall time + comparison/write time) × 57 / minimum(group chunk counts)` is a conservative full-horizon cost. The maximum over all eight pairs is multiplied by **2,080 pairs**, including the two full reverse-order banks; measured maximum source setup **including one cold first-step allowance** is added for all 128 sources; the original 15% margin, 30-minute audit reserve and five-minute stop reserve remain. This is a new measurement of the changed execution schedule, not a relaxation of the failed serial gate. Actual setup/warm-up time is already spent against the allocation deadline. The full cohort starts only if the recomputed time and storage gates pass.

## Scientific protocol retained

All sources **67000–67127**, all 32 original proposals, all 16 futures **100–115**, the source at step 60, original six-action prefix, frozen N32 continuation through first success or step 400, model/score/choice locks, exact command deduplication, primary and secondary estimands, source-level bootstrap, tie rules and early-success denominators are unchanged. All **2,288 prior selected continuations** must be reproduced exactly; repeated execution is never pooled. The comparison remains a post-result diagnostic on an inspected cohort, not fresh confirmation. Foresight is a reconstruction and FIERCE-inspired is an adaptation.

The new config is compared against the exact original protocol SHA256 `013805b109c15cb7047ea2e8b2516e9214bbfafb55f21ecadc99d097bbc2ce98`. Only `resources` and the added `pipeline` execution receipt may differ. The original collector, runtime, auditor, statistics, models, source inputs and old fixed checkout are untouched. The original independent scientific auditor runs after additional independent scheduling/profiling checks.

## Resources and feasibility

One H200, **32 CPUs / 96 GiB / 15h55m**; setup, engineering, collection and audit included. Two actual simulator groups use the CPU allocation. Original observed node topology has one hardware thread per core. GPU spending is bounded by **207 + 57,300 = 57,507 seconds**, below 57,600; cumulative CPU allocation is 30,622.1 CPU-minutes, also below the recorded 30,720 limit. No automatic retry is permitted.

At 09:01 Eastern November 26, project storage has **36.52 GiB and 13,839 inodes free**, exceeding the original 8 GiB output allowance plus 2 GiB reserve and 6,000 output inodes plus 2,000 reserve. No cleanup is required or performed. Public environments/caches remain job-temporary; persistent output is a new project directory. Unrelated pending VLM jobs are untouched.

Historical warmed serial measurements suggest a useful overlap opportunity: approximately 0.14 s inference and 0.09 s stepping per six-command chunk, with 57 chunks at the full horizon. Two interleaved candidates could approach 16 seconds per full-horizon pair plus restoration/storage overhead, compared with roughly 25 seconds sequentially. This analytical estimate is **not a measured pipeline result or guaranteed completion time**. The allocated-node gate, fixed before new scientific outcomes, decides feasibility. A failed gate stops before scientific collection and reports the measured constraint without shrinking the cohort or changing checks.

## Verification and receipts

- `software-tests.log`: 22 checks including original 15 and seven new scheduling/budget checks.
- `collector-regressions.log`: 11 original collector/statistics regressions.
- `local-engineering.log` and `local-engineering-verification.json`: excluded source 66990, two four-lane CPU groups, exact native, serial, pipeline and reverse-order checks through step 72. Full 16-lane CUDA equivalence still must pass on ICE.
- `launch.json`, `continuation.json`: immutable submission identity and current status when submitted.

On completion preserve all run files, Slurm/source/model/input receipts and previous serial engineering references in a new ignored local directory. Run `scripts/audit_visual_fullbank_pipeline.py --run <download> --parent runs/visual-baselines-fresh-2026-11-21-cluster --bundle runs/visual-baselines-fresh-2026-11-21-inputs --report reports/visual-fullbank-2026-11-26` with the pinned reference Python and one BLAS/OpenMP thread. It independently checks the new gate and both simulator groups before running the original complete scientific audit. Only verified findings may be reported. Retain all original attempted work and sync compact documentation/results to both private remotes. Do not modify a healthy running checkout.

## Submitted retry

**ICE job 7353925**, submitted **November 26 at 12:11:51 Eastern**, fixed revision `bab9f974dabdf1b651576cb5a58f5ff5ab30669c`. As of November 26 at 21:22 Eastern, the actual job is pending for priority with a tentative start estimate of **Friday November 27 at 02:38 Eastern**, superseding the earlier Saturday test-only estimate. No execution or scientific collection has started. If that start holds, the allocation cutoff would be 18:33 Friday; this is not a completion forecast. See `submission.json`, `launch.json`, and `status-2026-11-26-2122.json`.

All 128 states remain allocated. The job requests one H200, 32 CPUs, 96 GiB and 15h55m, including setup and independent node audit. Exact CUDA replay and the repaired complete-cohort timing/storage gate must pass before scientific collection. A reliable completion estimate requires the actual start and measured pipeline throughput. Storage at submission is 36.23 GiB and 13,433 inodes free; no cleanup occurred. Earlier artifacts and unrelated jobs are unchanged.

The saved `submit-prepared.py` is the executed submission receipt helper, **not an instruction to resubmit**. It refuses existing submission records and active duplicate jobs. The earlier connection interruption is resolved. Compact code/progress records are versioned; the compute checkout stays fixed at the submitted revision.
