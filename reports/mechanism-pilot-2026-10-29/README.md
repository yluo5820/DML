# Execution checks and first geometric pilot

Authorized October 29, 2026: perform the execution checks and first small pilot, prioritize the cluster where practical, and update RESEARCH_PROGRESS.md regardless of improvement.

## Frozen scientific choices

The protocol is [configs/mechanism_pilot_2026-10-29.json](../../configs/mechanism_pilot_2026-10-29.json). Two fresh development episodes, 27000–27001, supply execution checks. Four separate episodes, 27010–27013, supply the geometric diagnostic. These IDs were checked against existing configuration/report allocations before use. Source time remains step 40, episode deadline 400 and grip-friction multiplier 0.07 for continuity with the existing Can setup.

The correction is one world-x slice of the proposed continuous position map, with five fixed amplitudes (nominal, −1, −0.5, +0.5, +1), a 1 cm scale and the sin²(pi*j/9) envelope. The largest sampled displacement is about 9.70 mm. Its endpoints are not zero; no endpoint-continuity claim is made. Rotations, gripper and unused policy-prediction slots stay unchanged. The 1 cm scale is a declared experimental choice, not a controller-derived safety guarantee. The absolute controller uses neither delta-action scaling nor configured position bounds; actual controller goals are checked against requested xyz throughout the runs.

## Execution and measurement contract

Generate the nominal proposal once at step 40, then snapshot the post-sampling state. Execute its eight-command prefix (or terminate early on the common success/terminal rule), with actual observations appended exactly once by the existing backend. Request the next chunk from the resulting history. Unused prediction-tail commands are never executed. Exact replay uses original captured random states and is compared with the uninterrupted source continuation.

For independent repetitions, use candidate-independent SHA256-derived keys for future policy noise and existing Python/NumPy environment randomness, indexed by source, discovery/evaluation/preflight role, stream and absolute time. Policy draws are isolated from environment draws. This uses existing stochastic sources; it adds no physical noise. A limited direct-attribute probe checks for unhandled object-owned RNGs and records its scope. Repeated same-seed and different-seed policy queries check actual sampler variability. First-pending nominal actions are kept fixed.

Eight discovery streams evaluate every correction. The empirically best correction is fixed using nominal-first ties before eight fresh streams compare it to nominal. This selector has privileged simulator outcomes; it is not a deployable learned method. The frozen temporal-GRU ensemble is scored diagnostically and never selects the discovery winner. Its three model hashes were checked against the original frozen-model receipt. No training or model selection occurs.

Ceilings: eight preflight terminal executions and 224 geometric-pilot terminal executions. Source prefixes and interrupted attempts are recorded separately. If the selected action is nominal, fresh evaluations are shared rather than duplicated. Ineligible source IDs are reported without replacement. A positive effect is not required, and no CEM or enlarged study follows automatically.

## Resource decision

The shared ICE connection was verified. Read-only scheduling probes for 4 CPUs/12 GiB at both one and two hours, and 1 CPU/4 GiB at one hour, forecast starts around 03:30 Eastern on October 30. These were `--test-only` checks; no real job was submitted and unrelated jobs were untouched. Given the small bounded diagnostic, use the existing local CPU environment with four workers. The main bottleneck is simulation/continuation, not fitting. No GPU is requested. Sync source and documentation through the private remote for subsequent cluster work.

## Status and evidence

The local run started at 17:07:23 Eastern on October 29, with four CPU workers and a 19:07:23 hard cutoff. [launch.json](launch.json) identifies source revision `4f730985556ed90f4b29c97655272f08d8b8aea9` and the archived bundle. No actual Slurm job was submitted.

Both uninterrupted/restored nominal trajectories matched exactly, but the first attempt stopped in a new full-snapshot audit because custom controller buffers were compared by object identity. The separate [recovery record](recovery-001.json) identifies revision `c17f4580e9085a3ab92eabe574bd14ae5a09caf0`: the checker now compares class and all stored fields, and verifies the recovery-source hashes. A regression also rejects changed buffer contents/pointers. The original source, four completed trajectories and failed logs were preserved. Recovery reused them without changing protocol, models, actions, seeds or the original cutoff.

The run completed at 17:22:36 Eastern: about 15 minutes 13 seconds after the first launch, including the repair. All six allocated source episodes were eligible and completed. Both preflight sources passed all eight planned execution-check trajectories. The geometric pilot used 216 terminal executions, below its 224-execution ceiling: 160 discovery executions and 56 distinct fresh executions supplying 32 paired comparisons. Nominal selection at one source allowed its fresh execution to be shared. See [execution-summary.json](execution-summary.json).

The independent audit **passed**. It checked original and recovery archives, the exact two additive recovery changes, frozen inputs/models, all source IDs and trajectory matrices, candidate construction and executed actions, exact nominal replay, seed keys, fixed selections, and paired counts; it also recomputed the frozen scores. The report states which assertions are supported by runtime receipts rather than independently reconstructible saved arrays. The 24 focused action/runtime tests and eight independent-audit tests pass. Model provenance is recorded in [model-provenance.json](model-provenance.json). Completed prior experiments and their frozen bundles remain unchanged.

## Findings and next decision

The correction selected using discovery outcomes succeeded on 20 of 32 fresh continuations, versus 18 of 32 for nominal: four rescues and two lost successes. These repetitions are nested within just four source states. This is a descriptive local result, not an established population gain or a learned-method result.

The individual findings are more useful than the aggregate:

- At source 27010, the selected positive half-scale correction improved fresh success from 6/8 to 8/8. At 27013, the same correction changed 6/8 to 7/8.
- At 27012, the negative half-scale discovery winner reversed on fresh streams: 5/8 versus nominal 6/8, with one rescue and two lost successes. Choosing the empirical discovery winner did not guarantee improvement.
- At 27011, every correction failed on all eight discovery streams. The tie rule retained nominal. Fresh 0/8 versus 0/8 is shared nominal execution, not independent evidence that alternatives have equal value or that recovery is impossible.
- The frozen temporal score favored negative x monotonically at all four pilot states. This conflicts descriptively with source 27010's discovery pattern (negative full scale 2/8, nominal 6/8, positive half/full scale 8/8). That is a reason to investigate action-score usefulness. The score did not select the freshly evaluated correction, so this is not a fresh learned-selector evaluation or evidence of adaptive optimizer exploitation.

The next unresolved question is whether selecting by the frozen score on this same correction map helps on new source episodes. A small prospective comparison should include nominal and a matched unscored correction control, hold the geometry and models fixed, and select before outcomes. A simple grid argmax can isolate this question before introducing CEM. The larger continuous-search comparison remains a later option; these results do not warrant new training or a large-scale run by themselves. No subsequent experiment has been launched, and no axis, scale, checkpoint or stream allocation was tuned to these outcomes.

## Results and evidence

- [Full results, every paired outcome and limitations](RESULTS.md)
- [Comparison figure](mechanism_pilot.png)
- [Machine-readable results](results.json)
- [Independent verification and artifact hashes](verification.json)
- [Living research progress](../../RESEARCH_PROGRESS.md)
