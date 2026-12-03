# Fresh paired geometry evaluation — frozen protocol

Authorized November 1, 2026. This evaluates whether the development advantage of object-centered translation features survives fresh paired episodes. No model is retrained. The preceding fixed-update geometry result remains unchanged.

## Common model-selection rule

For each representation, select the single update with the lowest **ensemble development nominal-relative action-effect MSE**, from all nine previously saved updates: 0, 1, 10, 50, 100, 250, 500, 1000, 2000. Exact ties prefer the earlier update. Each ensemble retains the same three members (seeds 11, 22, 33), all evaluated at its selected update. Average success logits first; apply sigmoid afterward for probability metrics. No individual-member selection.

This common rule selects **update 250 for absolute coordinates** and **update 100 for object-centered coordinates**. The criterion was formulated after inspecting development curves and is frozen before any new test outcomes. It is a development-based selection procedure, not an unseen-development preregistration. Both arms already used the same 2,000-update training budget, information, initial functions, loss and 11,841-parameter head capacity. Their selected update counts differ: the fresh comparison concerns the representation pipeline with the same selection procedure, rather than an equal-iterate comparison. Do not change the selected updates after outcomes.

The development-selected constant action is also frozen now, using highest mean success across the same 32 development sources and eight futures, with candidate-order tie breaking. Portable weights, all normalization values, frozen parents and the selection receipt are hashed. Development predictions must reproduce on the cluster before any new cohort is collected. Development raw inputs in this check contain no old test outcomes and cannot be used to fit new parameters.

## Fixed collection allocation

- **128 fresh source IDs: 29000–29127.** None overlap configured prior train/development/test allocations. This cohort is not pooled with earlier outcomes.
- Engineering preflight IDs: **28990–28991**, never included in the effect estimates. Test collection waits for exact nominal replay and future-stream checks.
- Same Panda Can task, friction scale 0.07, fixed diffusion policy, step-40 decision, deadline 400. Change one eight-command chunk, then resume the same policy.
- Same five world-x corrections, in order: nominal, minus-full, minus-half, plus-half, plus-full. The maximum displacement is 1 cm with the same sin² envelope. This is a prescribed slice of a continuous correction map, not an arbitrary new candidate bank or a demonstrated continuous optimizer.
- Eight paired continuation streams, **100–107**, for every candidate at each eligible source. Randomness is indexed by source, stream and absolute time. These are nested within sources, not independent source episodes.
- Full reversed-order checks on IDs **29000 and 29064**, using stream 100. Retain full simulator traces there and on both preflight IDs; retain all observations/actions, trace digests and complete source snapshots elsewhere.
- Preserve every allocated ID. Verified terminal success before step 40 gives equal success for all selectors and is excluded only from conditional action-error/ranking metrics. No favorable-source selection or replacement of difficult IDs.
- Freeze scores, chosen actions, model/data hashes and correction audits before any future outcome. Completed records resume only under matching identities. Budget: at most 48 execution attempts per test source, four per preflight source; 6,152 attempts total. Planned complete collection is at most 5,138 executions including replay/order checks.

## Endpoints and comparison methods

**Primary:** object-centered minus absolute source-average terminal success across all 128 allocated sources. Calculate a paired source-cluster percentile interval with 10,000 bootstrap draws, fixed seed 2026110101. Include rescues and lost successes and per-source differences. This assesses fixed selected ensembles; uncertainty does not include retraining on a new adaptation dataset.

Report both ensembles and every member, nominal, uniform expected selection, always-minus-full, the development-selected constant, the privileged split-half simulator selector, same-bank hindsight and the per-future hindsight bound. The split-half diagnostic averages all 35 balanced 4/4 partitions in both directions, always choosing with one half and measuring on the other; aggregate within source before bootstrap. It is not a learned deployment method. Same-bank hindsight chooses one action after seeing all eight futures and is optimistic. Per-future hindsight may choose separately after each future and is a still looser bound.

Secondary metrics: paired difference in nominal-relative action-effect MSE on eligible sources, zero-effect MSE comparator, source-averaged pair concordance with empirical-label ties and denominators, chosen-action distributions and all member results. Probability error uses sigmoid of the mean logit, consistent with checkpoint selection. Secondary comparisons are descriptive and intervals are not adjusted for multiplicity. Do not swap the primary endpoint or promote a favorable member or baseline after testing.

## Resources and execution safeguards

Prioritize ICE: one CPU node, **32 CPU cores, 64 GiB, no GPU, four-hour wall cap**. Use a new fixed checkout and the existing policy assets; do not change any earlier run or unrelated job. Build a disposable compute-node environment, save output in home storage, and require at least 1 GiB free before startup. The previous 224-source run occupied about 514 MiB; this smaller allocation is expected to fit without deleting files. Storage and model hashes are rechecked before launch.

Initial runtime estimate is roughly **1½–2½ hours after job start**, plus queue time. One preassigned test source supplies timing only; it stays in the cohort and cannot alter model selection. The throughput gate uses a 2.5× measured branch-time allowance plus 30 minutes for startup/verification. If this cannot fit the remaining cap, stop with preserved artifacts rather than shrinking the cohort. Reserve the final ten minutes for verification. Existing outputs and partial attempts remain on any failure.

The collector reuses the established paired bank worker with explicit validator/scorer injection; the original pilot's default behavior is unchanged. Tests cover frozen selection/ties, rejection of changed allocations, correct logit ensembling, disjoint-future evaluation, and early-success/source weighting. The exact replay checks run inside the allocation.

After completion, download a new ignored local run, independently verify every ID, bank, input/model/source identity and pre-action lock, reproduce predictions and source-cluster estimates, then update the progress record and deliver findings. Negative and inconclusive outcomes are valid. No follow-up method change, test retuning or additional scientific round is authorized by this protocol.

## Status

**Completed and independently verified.** ICE job 6756021 finished November 1 at 3:41:51 p.m. Eastern after 1 hour 22 minutes. All 128 fresh sources and all 5,120 main branches are included; there were no early-success exclusions. Frozen weights, selection receipts, causal inputs and choices, exact recorded branch commands and simulator replay/order checks passed. The downloaded auditor's shared-path and cross-platform rotation handling is documented in [AUDIT_REPAIR.md](AUDIT_REPAIR.md); the collected experiment is unchanged.

Primary object-centered minus absolute success: **+5.76 percentage points [95% paired interval +1.27, +10.25]**. See [verified results and interpretation](RESULTS.md), [comparison figure](evaluation/comparison.png), [independent verification](independent-verification.json), [completion receipt](completion.json), and [launch identity](launch.json). All member results and privileged controls are retained. No follow-up experiment was launched.
