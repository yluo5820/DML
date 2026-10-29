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

Implementation and integrity checks are in progress; numerical results will be added only after the planned cohort and raw evidence are audited. Runtime, launch identity, fixed source revision and artifact paths will be recorded in launch records here. All completed prior experiments and frozen bundles remain unchanged.
