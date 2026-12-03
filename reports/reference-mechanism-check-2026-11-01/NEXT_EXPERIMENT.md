# Proposed first experiment: proposal headroom versus score selection

Status: **proposal for discussion, not launched**. This is a mechanism pilot in a released reference system. It does not modify the custom Can method or authorize a full Mulligan collection/retraining campaign.

## Question and rationale

When critic-guided selection yields little extra success, are useful alternatives missing from the actor's proposals, or are they present but not selected? The completed diagnostics show useful action information in our custom score and near-maximization of its scalar objective, but they do not resolve this distinction. Released Mulligan records show that reranking effects vary by task and round. That behavior is already reported in the literature; our intended added evidence is the **measured same-state alternative-outcome structure behind selection performance**, followed by a prospective test of the resulting explanation.

Start with the previously named official example, **Square-Narrow round1 baseline, seed1**, rather than selecting the best or worst cell from today's table. This is the HiL-IDQL reference implementation from the Mulligan release, with the baseline collection arm. It is not a reproduction of the complete Mulligan collection strategy. It also does not prove that this cell explains every sign change in the published table.

## Fixed reference and engineering gate

- Source revision: `bc42da1fe42274e41b59e6d5c84d4fceb7ad5ef8`.
- Deployed DIVL checkpoint: `mulligan/sim-square-narrow-r01-baseline-divl`, revision `cfde1ce3b7d40de46995fc8b335708f46c817442`, `seed-1`.
- Parent actor checkpoint: `mulligan/sim-square-narrow-r01-baseline-idql`, revision `e4c8346e99eddb0e6e59dfee58a3cbdd9d160368`, `seed-1`.
- Download/hash both checkpoints and statistics; verify exact actor tensor/normalization identity and all prediction/execution horizons. The current completed reference check verifies metadata lineage only.
- Use the release's supported environment and six-command execution prefix. Verify actor/Q input normalization, action units, score aggregation, queue-empty boundaries and generated/executed command identity. Do not reuse the Can simulator configuration as though it were the native Square environment.
- Verify snapshot/restore of physics, controller, environment, policy queues and all random streams. Compare an unbranched native continuation with its restored counterpart; reverse branch order on separate engineering sources. GPU inference repeatability must be measured before claiming exact replay; freeze an explicit numerical/determinism contract before scientific collection if bit equality cannot be obtained.
- Exclude engineering IDs 30990–30991 from estimates. No scientific outcome or favorable checkpoint choice is allowed during engineering. If portability or exact-state restoration fails, resolve it first instead of reporting an adapted system as reproduced.

## Scientific design

**Cohort:** 32 fresh reset/source IDs 31000–31031, from the native Square-Narrow initial-state distribution, independent of the released evaluation grid and our Can cohorts. Generate and lock a hashed placement manifest before rollouts. Use each source's native N=32 prefix and take the snapshot at **step60**, a six-step chunk boundary. This fixes decision time without selecting failures or high-disagreement states. An early success remains in the allocated utility denominator with zero additional benefit; report the eligible denominator separately. Do not replenish it with a harder source.

**Proposals:** one frozen actor-generated bank of **32 native six-command executable prefixes per eligible source**. Independent, recorded diffusion draws; no handcrafted translations, gripper hacks or merged generator menu. Randomly order the bank with a separate fixed stream, preserving nested prefixes K=1,2,4,8,16,32. Lock commands, both Q values, min-Q aggregate and all learned-score choices before executing any branch. In this setting actor sampling is the published proposal algorithm; the pilot does not claim the conclusion holds for every policy training method.

**Outcomes:** execute every distinct command prefix from the same snapshot, then resume the **same frozen deployed N=32 controller** until the native step400 deadline. Use 16 continuation streams per action, paired by source/future across candidates and independent of the proposal stream. Pair random draws by future chunk index so differing draw consumption or branch order cannot contaminate comparisons. Do not reuse candidate-generation randomness as continuation randomness. Bit-identical commands may share execution, with multiplicities retained when calculating the expected result of a uniformly chosen proposal.

**Reference controls:** the first randomly ordered proposal, uniform-over-bank expected utility, min-Q selection at each nested K, and a privileged outcome-based selector. The uniform expected control is the average of action success estimates, not a separately tuned random policy. Include native whole-episode N=1 and N=32 runs on the same fresh reset manifest as a separate, small fidelity check; do not pool them with the one-decision endpoint or promise recovery of a five-training-seed published mean.

**Independent outcome selection:** split futures into fixed groups A=100–107 and B=108–115. Use A only to choose an empirical-best action and B only to measure its value; reverse their roles and average the two differences within source. Fix earlier-slot ties. The critic's choice never uses outcomes. This prevents a same-bank noisy maximum from masquerading as attainable improvement. Retain the same-bank maximum only as an explicitly optimistic diagnostic.

## Primary endpoint and what it can distinguish

Primary: **source-average terminal-success difference between the cross-evaluated outcome selector and the native min-Q selector at K=32**. Keep all 32 allocated sources, eight evaluation futures per direction, and average directions before the source bootstrap. Freeze 10,000 draws and a new seed in the execution protocol. Report all source differences, paired rescues/lost successes, means and intervals, plus the outcome-selector and critic gains versus uniform.

| Result pattern | Supported interpretation | What it does not establish |
|---|---|---|
| Outcome selector beats both uniform and critic on separate futures | Useful alternatives exist in this fixed bank; the deployed score leaves measurable decision utility unexploited | Whether the cause is data support, learned representation, Bellman targets, or objective/continuation mismatch |
| Outcome selector and critic both improve over uniform, with a small well-resolved gap | The score captures much of the improvement recoverable by this finite-outcome selector | Global optimality or absence of better actions outside the bank |
| Higher K raises the best learned score while held-out utility declines, although the cross-evaluated selector still improves | Evidence consistent with increasingly selecting score/utility mismatches | A proof of erroneous calibrated success probabilities or a unique training cause |
| Both selectors show little gain and action effects fail to repeat across halves | Limited bank headroom and insufficient label precision remain competing explanations | “There are no better actions” from a nonsignificant result |

The primary is a finite-data selector comparison, **not an oracle-regret estimate with known optimal actions**. With only 32 sources, uncertainty can be substantial. Report bounds/uncertainty rather than demanding significance. A failure to separate the selectors is inconclusive unless the interval excludes the predeclared practically meaningful difference; even that does not establish that the finite-outcome selector found the true best action.

Secondary measurements: within-state rank concordance with outcome ties, rank repeatability across A/B, distribution of action advantages, choice disagreement between Q members, concentration of selected actions, and utility versus nested K. Use pointwise descriptive intervals or a preregistered simultaneous procedure for the K curve; do not select the best K after evaluation. Proposed practical comparison scale: 5 percentage points, to be frozen before collection rather than selected from the result.

## Objective and continuation caveat

The released critic is trained with discounting, implicit-value bootstrapping and human-intervention penalties. It is not supervised as our Can model's fixed-policy terminal-success probability. Primary utility uses the paper's deployment goal, autonomous success by the native deadline. Also retain native reward/time traces and report discounted autonomous reward as a secondary diagnostic. Autonomous continuations cannot recreate hypothetical human intervention penalties, so this secondary quantity still does not exactly reproduce the training target.

Consequently, a positive primary gap identifies **decision misalignment for the specified continuation**, not necessarily an implementation bug or miscalibration of the critic's intended target. Testing another continuation or removing a reward component would be a separately motivated follow-up, not a silent extra arm. No Bellman-target or representation change is part of this pilot.

## Resources and stopping rule

Prefer ICE: **one H200, 32 CPUs, 64 GiB**, isolated temporary environment and bounded resumable output. No training is needed. Maximum main branch count is 32×32×16 = **16,384 continuations**, reduced only by exact-command deduplication or verified early success, not by changing the cohort. The separate native fidelity check and engineering executions add a small, explicitly accounted cost.

Do not promise an arrival time from the two-minute public-record verifier: it does not run physics or policy inference. The authors describe full native evaluations taking hours, with large hardware/workload variation. Measure setup, batched inference, physics, recording, replay checks and bytes per continuation on the excluded engineering inputs first. Then use a conservative projection including validation and at least 20% reserve. Proposed total compute cap is **eight GPU hours**, within the user's 16-GPU-hour per-task limit; choose the smallest walltime request that credibly fits the frozen full workload. Queue time is additional.

If the full workload cannot fit the cap or storage headroom, return with the measured constraint before scientific collection. Do not silently reduce candidates, futures, sources or verification. Persistent storage was tight in earlier runs: measure it again, use temporary storage for the environment/cache, preserve all scientific outputs, and never delete earlier experiments to make room.

## Scope after this pilot

This experiment moves the main program into a published reference while using our branching infrastructure. It does not claim a new optimizer, explain all of Mulligan, or establish transfer from Can. A later independent cohort/cell must test a prediction from the diagnosed mechanism—for example, whether higher search budget becomes harmful in states with repeatably misranked alternatives. A further Can response-curve study or the geometry/conditioning study remains useful as a controlled secondary case, chosen only if it resolves the same mechanism. No new model needs to win for this program to be useful.

Natural failure prediction remains a separate part of the program. A value function used for action selection must not be relabeled as an alarm detector or judged as though its training target were a calibrated failure probability. This first pilot studies the use of action information; it does not replace the planned comparison of natural-failure monitors.
