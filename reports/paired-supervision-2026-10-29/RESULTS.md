# Paired supervision pilot: verified results

**The added paired loss did not improve action selection in this pilot.** P and B chose exactly the same action at every one of the 64 fresh test states: full negative x at 63 states and full positive x at one. Both achieved **308/512 successful continuations (60.16%)**, versus **313/512 (61.13%)** for the unmodified policy. The checkpoint parameters differ, so this is identical observed behavior, not accidentally reused models.

**Useful alternatives were present.** A privileged simulator selector choosing with four continuations and evaluating on the other four, then swapping halves, achieved **72.66%**, or **+11.52 percentage points** over nominal, with a paired 95% source-cluster interval **[+5.66, +17.97]**. This is a diagnostic using additional outcome information, not a deployable learned method or the true optimal action value.

## What was held fixed

The same frozen Can policy, step-40 intervention, eight-command chunk, friction setting, causal temporal inputs and smooth one-dimensional correction map were used throughout. Five values on that map (zero, −1, −0.5, +0.5, +1 times the prescribed x envelope) define this bounded diagnostic. There is no CEM, uncertainty gate, representation change or mixture of unrelated intervention heuristics. Each corrected chunk is followed by the original policy.

All **128 training**, **32 selection**, and **64 fresh test** sources completed, each with five corrections and eight future streams. There were **zero early-success exclusions** in any split. The cluster completed **8,983 terminal executions**: 8,960 main branches, eight preflight continuations and 15 reversed-order checks. The 53 prior local engineering executions remained separate. Eight futures per state provide repeated measurement; the test sampling unit is **64 states**, not 512 independent episodes.

| Arm | Additional training labels | Objective | Checkpoint selection |
|---|---|---|---|
| F | None | Previously trained natural failure predictor | Previously frozen |
| N | 128 sources × nominal × 8 futures = 1,024 outcomes | Pointwise BCE | Common 32-source branch-based difference-MSE criterion |
| B | 128 sources × 5 corrections × 8 futures = 5,120 outcomes | Pointwise BCE | Same criterion, including epoch zero |
| P | Exactly the same 5,120 outcomes as B | BCE + nominal-relative probability-difference MSE, weight 1 | Same criterion, including epoch zero |

Each arm contains three members; N/B/P begin from the corresponding same pretrained temporal members with unchanged normalization. B versus P isolates the added objective under the shared selection procedure. B versus N also changes outcome-label count and action coverage, so it does not establish equal-cost data efficiency. N receives branch information through checkpoint selection even though its gradient labels are nominal only.

## All planned comparisons

Intervals below concern the paired difference from nominal, resampling whole source states while retaining all eight futures. Positive values are better.

| Method | Success | Difference vs nominal | Paired 95% interval | Rescued / lost futures |
|---|---:|---:|---:|---:|
| Unmodified policy | 61.13% | +0.00 pp | [+0.00, +0.00] | 0 / 0 |
| F: frozen natural detector | 61.72% | +0.59 pp | [-7.81, +9.18] | 75 / 72 |
| N: nominal-label adaptation | 60.16% | -0.98 pp | [-9.57, +7.81] | 72 / 77 |
| B: all-branch BCE | 60.16% | -0.98 pp | [-9.57, +7.81] | 75 / 80 |
| P: BCE + paired difference loss | 60.16% | -0.98 pp | [-9.57, +7.81] | 75 / 80 |
| Uniform random (expected) | 58.09% | -3.05 pp | [-7.30, +1.41] | 51.2 / 66.8 |
| Always full negative-x correction | 60.16% | -0.98 pp | [-9.57, +7.81] | 75 / 80 |
| Development-selected constant (nominal) | 61.13% | +0.00 pp | [+0.00, +0.00] | 0 / 0 |
| Split-half simulator selector (privileged) | 72.66% | +11.52 pp | [+5.66, +17.97] | 74 / 15 |
| Realized hindsight (optimistic) | 83.98% | +22.85 pp | [+17.19, +28.91] | 117 / 0 |

**Primary P minus B:** 0.00 percentage points, observed bootstrap interval [0.00, 0.00]; zero rescues and zero losses relative to B. This interval collapses because the selectors made the same choices on every observed test state. It does **not** establish population equivalence, equal models, or an absence of differences on unseen states or newly trained cohorts.

P versus nominal is −0.98 pp [−9.57, +7.81], with **75 rescues and 80 lost successes**. The same net success count as the always-negative control does not mean identical choices: P/B selected positive x at one state, whose observed outcome vector matched that of negative x. The development-selected constant was nominal, fixed before the test. Uniform outcomes and rescue/loss counts are expectations, hence fractional.

Realized hindsight selects using the same outcomes being scored; its 83.98% is an optimistic realized-outcome ceiling. The split-half comparison avoids reusing its action-selection futures for evaluation, but still receives privileged simulator outcomes. Its 74 rescues and 15 losses show that even this noisy selector sometimes harms success.

## Did ranking itself improve?

| Arm | Action-difference MSE ↓ | Within-state concordance ↑ | Nominal-failure AUROC | Negative / positive full-scale choices |
|---|---:|---:|---:|---:|
| F | 0.116340 | 58.97% | 0.6520 | 57 / 7 |
| N | 0.116183 | 55.41% | 0.6573 | 59 / 5 |
| B | 0.116030 | 54.66% | 0.6493 | 63 / 1 |
| P | 0.116055 | 55.57% | 0.6496 | 63 / 1 |

Concordance averages within-state agreement with the ordering of eight-future empirical success means. There were **55 informative states and 436 unequal-mean action pairs**; equal empirical means were omitted, score ties would receive half credit, and no ensemble-score ties occurred on those informative pairs. The nine excluded states for this metric are empirical all-action ties, not missing collection. These noisy action means are not true action values. The AUROC is descriptive and pools repeated nominal futures with a common state score.

P minus B action-difference MSE was **+0.00002475**, 95% source interval **[−0.00000226, +0.00005276]**; lower is better. Its slightly higher descriptive concordance does not translate into different selected actions or an established improvement. The experiment therefore does not show that the supervision fixed action ranking.

All three members are retained. Their individual test success percentages are shown below for transparency, not for selecting a member after seeing the test.

| Arm | Seed 11 | Seed 22 | Seed 33 |
|---|---:|---:|---:|
| F | 65.62% | 60.94% | 50.98% |
| N | 58.59% | 60.16% | 57.42% |
| B | 63.67% | 60.16% | 59.57% |
| P | 63.67% | 60.16% | 58.98% |

## Interpretation and the next useful question

This separates three parts of the program. The execution and intervention mechanism works under the tested contract. Nominal failure prediction is a different task from choosing between interventions; modest AUROC does not establish useful action ranking. The split-half simulator comparison supports the existence of useful distinctions within this action family, while the learned selectors did not reliably use them. None of these conclusions depends on assuming imitation learning is the only way to train a policy.

The result shows no gain from this particular paired-loss adaptation on this fixed cohort and action family; it does not rule out paired supervision generally. The matched B/P comparison also does not identify architecture, action representation, optimization strength, ensemble aggregation or data coverage as the unique cause.

The training receipts offer a useful diagnostic lead: average member training difference-MSE changed only from **0.103579 to 0.103168 (B)** and **0.103152 (P)** at the selected epochs. Selection MSE likewise moved only slightly. This is descriptive evidence that fitting the action differences remains weak even before fresh evaluation; it is not proof of a particular failure mechanism or proof that more data cannot help.

Before spending on more rollout collection, the next proposed study should use the existing training/selection data to check whether the current representation and gradients can fit the paired target, compare against a simple explicit state–correction representation, and examine ensemble cancellation. Keep those analyses separate from this test cohort; freeze any new model/representation protocol before a new held-out evaluation. A changed input representation or objective scale would be a new experiment, not a repair of these results.

## Verification and resources

ICE job **6667825** completed with exit code 0 at **22:41:31 Eastern, October 29**, after **2 h 21 min 56 s**, using 32 CPUs and no GPU. The frozen source revision is `ef6f20d8b87c1ed04202ee6d1e1d95f9b18db564`.

The independent local audit verified **28,831 unique file hashes**, all 134 archived source files against the fixed Git revision, complete source IDs and branch banks, unchanged model/selection receipts captured during collection, identical normalization, checkpoint minima and common training schedules. It reconstructed causal candidate inputs and executed corrections, checked choices precede outcomes, confirmed two exact nominal replays and all 15 reversed-order trajectory comparisons, and recomputed every planned outcome total, paired interval, rescue/loss count, ranking metric and member result. Local model inference reproduced every ensemble choice; maximum cross-platform logit difference was 9.54e-07. No model, threshold or action map was changed after test outcomes.

Intervals condition on these fitted models and this adaptation cohort. This remains one task, one decision time, one one-dimensional correction family and eight future samples per state. There is no cross-task generalization or safety claim.

- [Independent verification receipt](independent-verification.json)
- [Original cluster report](cluster-evaluation/RESULTS.md) and [complete numerical results](cluster-evaluation/results.json)
- [Raw predictions and outcomes](cluster-evaluation/raw_predictions.json)
- [Comparison figure](cluster-evaluation/comparison.png)
- [Frozen model and selection receipts](freeze-during-test/download-receipt.json)
- [Launch and execution record](README.md)

Full downloaded run: `runs/paired-supervision-2026-10-29-cluster` (kept outside Git; original cluster output preserved).
