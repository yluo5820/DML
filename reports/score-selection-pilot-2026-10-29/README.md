# Prospective frozen-score selection pilot

Authorized October 29, 2026 after the first geometric pilot. This is a new small development experiment, motivated by that pilot's score/outcome mismatch. It preserves the previous results and does not pool the cohorts.

## Question and comparisons

Does choosing a correction using the existing frozen temporal score improve subsequent execution on new starting states? The primary comparison is score-selected success minus nominal success. The secondary comparisons are score-selected minus uniform-control success and uniform-control minus nominal success.

All three rules use the same five-point slice of one mathematical correction map: nominal, negative full/half scale and positive half/full scale. The world-x scale remains 1 cm with the existing sin² envelope over eight absolute position commands; rotations and gripper stay fixed. This is an exhaustive grid choice within a restricted one-dimensional slice. It is not CEM, continuous-space optimization, or a new mixed collection of unrelated action types.

- **Nominal:** execute the frozen policy's original chunk.
- **Score-selected:** maximize the negative mean failure logit of the same three frozen temporal GRUs. Exact score ties use the declared order, which puts nominal first. Choose once per source state, before outcomes.
- **Uniform control:** sample uniformly from the same five choices, including nominal, independently for each source and evaluation stream. Freeze the complete schedule before outcomes. This is a stochastic selection rule; the score-selected rule is deterministic at a given source.

There are no discovery rollouts, training updates, threshold tuning, checkpoint selection, or changes to the correction radius/axis. The score's choice is not based on simulator outcome labels. Independent selector randomness is separated from future policy/environment randomness. All rules share the same future stream within a source/stream pair. Identical choices share the same saved execution; no execution is shared across different sources or streams.

## Allocation and interpretation

Two new execution-check episodes: 27100–27101. Eight new pilot episodes: 27110–27117. Eight evaluation streams per eligible pilot source: 100–107. The protocol uses a new random root, 2026102902. Existing configuration allocations and report references were checked for overlap before collection.

The task remains Can, grip-friction multiplier 0.07, intervention at step 40 and deadline at step 400. All allocated sources must be accounted for. Episodes already terminal before the decision are reported as ineligible without replacement; they are distinct from incomplete collection. Preflight failure blocks the pilot. The maximum is eight preflight plus 192 pilot terminal executions, with deduplication reducing actual cost.

Report all three outcomes, selections, rescues and lost successes for every source/stream. Aggregate with equal source weights. Repeated futures are nested within eight source episodes; 64 paired continuations are not 64 independent source episodes. This is a descriptive development pilot, not a powered population test. Positive, null and harmful results are all retained. Natural failure prediction accuracy and local score-guided action utility remain different claims.

The existing replay, action conversion, controller, snapshot and RNG checks are reused. The runner saves its selection receipt and an append-only selection/evaluation event log before running the continuations. The independent audit checks causal inputs, hashes, candidate reconstruction, frozen selections, uniform schedule, complete coverage and paired outcomes. A local event log is additional evidence, not an externally authenticated chronology.

## Resource decision and status

Scheduling-only ICE probes forecast an eight-CPU start at 05:04 and a four-CPU start at 05:05 Eastern on October 30. No real job was submitted and unrelated jobs were untouched. An initial probe used an incorrect account and was rejected before allocation; the recorded successful forecasts use the project's configured `coc` account. Given the preceding pilot's measured throughput, use four local CPU workers, an estimated 10–20 minute collection time, and a one-hour hard supervisor cutoff. No GPU is required. Source and reports will be synced through the existing private Git remote.

The implementation passes 11 prospective-runner tests and 10 independent-auditor tests. A separate protocol/code review found no launch blocker. The frozen models still match their original selection receipt.

The local workflow started at **17:56:01 Eastern on October 29**, using frozen source revision `e5da3c271f0d719b3eb25c6e87d2525b85868b4d`, and completed successfully at **18:02:21**, after 6 minutes 20 seconds. This was faster than the conservative 10–20 minute estimate and within the 18:56:01 hard cutoff. [launch.json](launch.json) records the archive hash, process and command. The frozen bundle is `runs/score-selection-pilot-2026-10-29/collector-source`. All ten allocated source episodes were eligible and complete. Both execution-check states passed all eight preflight continuations; the pilot used 167 of its maximum 192 terminal executions. No recovery or extra simulation round was needed.

The independent audit **passed**, including all source IDs, frozen model/input/code hashes, causal score reinference, exact prospective selections, uniform schedule, event ordering and hashes, candidate/trajectory correspondence, replay checks, complete execution matrices and paired outcome counts. The final figure was visually inspected. See the detailed report for the limits of saved runtime evidence.

## Result and interpretation

| Rule | Successes across 64 paired continuations | Observed rate |
|---|---:|---:|
| Nominal | 52/64 | 81.25% |
| Frozen score selection | 52/64 | 81.25% |
| Uniform control | 48/64 | 75.00% |

The primary comparison shows **zero observed net improvement**, with **10 rescues and 10 lost successes**. Equal totals do not establish equivalence or harmlessness. At source 27116, nominal succeeded on all eight continuations while the selected correction failed on all eight. Improvements at other states offset this concentrated harm. The score-versus-uniform comparison had 12 rescues and eight losses, an observed difference of four successes; this is a descriptive result on eight sources, not an established population advantage.

The score chose the largest negative-x residual, `minus_full`, at every pilot state. On this cohort its actions are therefore identical to an unscored rule that always applies that same relative correction to the nominal policy chunk. The nominal chunk itself still depends on the state. Consequently, the difference from uniform cannot be attributed to useful context-dependent selection. This exact behavioral equivalence uses the recorded choices and does not require any new counterfactual simulation.

A post-run inspection of the already saved ensemble outputs found disagreement about the highest-scored correction at four of eight states. At the harmful source 27116, the ensemble's selected-versus-nominal score margin was about 0.00206 logit units, with one member preferring the opposite direction. These are exploratory diagnostics, not calibrated uncertainty or grounds for selecting a new member, threshold or gate on this cohort. No such selection was made. All member choices and margins are in [score-member-diagnostic.json](score-member-diagnostic.json).

## Next research decision

Keep this result as evidence about the current natural-rollout score within the tested correction slice. It does not invalidate failure prediction generally, intervention supervision, or the overall framework. No adaptive optimizer ran, so this is not evidence of adaptive optimizer exploitation.

Before adding CEM, larger data collection or new training, inspect the existing action-response curves, feature normalization, member disagreement and the saved geometry/trajectories across the full cohort. Use 27116 as an explicitly outcome-selected diagnostic example while retaining every other state. The question is why this score favors the same correction despite heterogeneous physical effects, and whether that reflects an encoding problem, a learned directional association, or inadequate intervention information. The present results do not distinguish those explanations. Any future abstention rule or revised supervision should be specified before evaluation on new sources; this cohort must not be used to claim a tuned improvement. No further experiment has been launched.

## Evidence and artifacts

- [Complete results and every paired outcome](RESULTS.md)
- [Comparison figure](score_selection_pilot.png)
- [Machine-readable results](results.json)
- [Independent audit and hashes](verification.json)
- [Execution summary](execution-summary.json)
- [Source allocation check](allocation-check.json), [model provenance](model-provenance.json), and [resource decision](resource-decision.json)
- [Living research progress](../../RESEARCH_PROGRESS.md)
