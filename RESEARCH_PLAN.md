# Research plan for policy guided action refinement

Updated December 6, 2026. This is the current entry point for the project's direction, evidence, next decisions and deferred alternatives. The [research progress log](RESEARCH_PROGRESS.md) preserves the chronological record; the [detailed mechanism plan](reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md) preserves the original proposals, mechanism cards and literature links.

## Main question and chosen direction

**When does failure-related information help action search improve a learned policy, and how does the search process change what the evaluator needs to know?**

We study three interacting components: a learned policy proposes a useful starting motion; structured search creates executable alternatives around it; a learned evaluator helps choose or improve those alternatives. The policy also continues execution after the intervention. This retains neural learning as a core component while making candidate construction and optimization central research questions.

The two linked questions are **what information supports useful action comparisons** and **how to use that information**. A detector might recognize a difficult situation without distinguishing which action would improve it. Conversely, an action-sensitive score might help rank a fixed bank yet become unreliable when an optimizer searches for extreme scores. Ranking, triggering recovery, guiding proposals and supplying an optimization cost are different uses to test.

Our first chosen route is **policy-centered refinement**: move the endpoint of the policy's short motion, or bend its path while keeping its endpoint. GTDynamics constructs a coherent robot-motion reference; a verified conversion produces commands for the original controller; the frozen evaluators score those exact commands. The immediate pilot uses a fixed set of refinements. Adaptive search is a subsequent question.

```mermaid
flowchart LR
    P[Learned policy proposes a short motion] --> R[Structured local refinements]
    R --> C[Convert to executable commands]
    C --> E[Learned evaluator selects a candidate]
    E --> X[Execute one short chunk]
    X --> F[Same learned policy continues]
```

The contribution target is an experimentally supported explanation of the interaction between proposal structure, evaluator information and decision procedure. It does not require our custom detector to win. Critic-guided action selection and optimization are established ideas; combining a neural score with GTDynamics is not sufficient novelty by itself. Our initial study freezes the actor and evaluators rather than learning an actor–critic feedback loop.

## What the completed work tells us

| Evidence | Main observation | Implication for the plan |
|---|---|---|
| Seven-score Can experiments, original 256-source pilot and independent 1,024-episode replication | Failure discrimination on natural rollouts and success after choosing among actions are distinct evaluation questions. Auxiliary future prediction has no established advantage over the matched temporal GRU. | Keep natural prediction and within-state action utility separate; preserve both cohort results. |
| Three paper-based implementations and common Square-Narrow evaluation | Released Mulligan actor/critic, Foresight reconstruction and FIERCE-inspired adaptation are runnable and locally tested. Neither visual selector established an advantage over native Mulligan in the initial 128-source selected-candidate evaluation. | These are concrete reference implementations with different inputs, targets and training histories, not three full paper reproductions or a causal ranking of paradigms. |
| Full candidate bank, verified December 1 | All 128 sources × 32 actor proposals × 16 paired futures were evaluated. Native selection succeeded at 80.86%, Foresight at 80.47%, and FIERCE-inspired at 79.39%. Candidate-average outcomes varied in 27/128 states; the other 101 had identical observed outcomes throughout their banks. | Small average gains can coexist with useful action effects in a minority of states. Candidate coverage, timing, continuation recovery and evaluator limitations remain competing explanations. |
| Structured policy-refinement pilot, verified December 6 | All 32 fresh states and 18 logical candidates are verified. Foresight minus uniform is +2.13 pp [−1.82, +6.73]; privileged opposite-half selection exceeds nominal by +9.77 pp [0.78, 20.31]. A secondary native-critic/path-bend signal appears. | The bank contains useful alternatives; investigate learned ranking and family/selector interactions without replacing the original inconclusive primary. |
| Earlier scalar continuous-correction pilot on Can | CEM37 minus Grid5 was +2.34 percentage points, with a paired 95% interval of [−1.17, +6.64]; CEM37 minus equal-budget Uniform37 was +0.20 [−1.95, +2.15]. All three improved over nominal in that setting. | Useful corrections do not establish an adaptive-search advantage. Compare adaptation against equal-budget nonadaptive coverage, not just a smaller grid. |
| Custom geometry score | Object-centered encoding improved over absolute encoding in its fresh paired Can experiment. | Retain it as a secondary representation case study and inspectable instrument. It does not explain the Square-Narrow results or demonstrate task transfer. |

In the full bank, the privileged opposite-half selector improved over native by **+0.88 percentage points [−0.20, +2.20]**. It selects using half the futures and evaluates on the other half. This finite-label diagnostic is not a true oracle or a bound on all achievable headroom. Learned ordering was weak on the variable states, while outcome ordering was partly repeatable across halves. The evidence supports investigating both the available alternatives and the information used to choose them; it does not identify a single cause.

Sources: [current evidence overview](RESEARCH_PROGRESS.md#current-project-position--december-3-2026), [implementation scope](reports/paper-baselines-local-2026-11-06/README.md), [fresh baseline comparison](reports/visual-baselines-fresh-2026-11-21/INTERPRETATION.md), [verified full-bank findings](reports/visual-fullbank-2026-11-27/INTERPRETATION.md), [continuous-correction findings](reports/continuous-geometry-2026-11-01/INTERPRETATION.md), [geometry results](reports/geometry-fresh-2026-11-01/RESULTS.md).

The full bank expands the previously inspected 128-source comparison; it is a mechanism diagnostic, not an independent replication. Can and Square-Narrow studies use different policies, interventions and cohorts, so their rates must not be pooled or treated as one method leaderboard.

## The current refinement pilot

**Verified complete, December 6 at 20:40 Eastern:** all 8 development and 32 fresh states passed the independent audit, followed by local hash/statistical cross-checks. Foresight reaches 70.70% versus 69.14% nominal; its primary gain over uniform is +2.13 pp [−1.82, +6.73], inconclusive. Privileged opposite-half selection reaches 78.91%, +9.77 pp [0.78, 20.31] over nominal. Useful alternatives exist in the tested bank, while learned selection remains the unresolved part. [Verified report](reports/policy-refinement-pilot-2026-12-01/RESULTS.md) · [verification](reports/policy-refinement-pilot-2026-12-01/verification.json).

| Element | Frozen design |
|---|---|
| Task and anchor | Square-Narrow/Panda; released seed-1 round-1 DIVL N32 controller; its selected chunk at step 60 |
| Intervention | Six commands over 0.3 seconds; translation changes only; original rotation, gripper, controller, continuation policy and deadline 400 retained |
| Endpoint family | Smoothly shift the end of the short motion from the same starting state |
| Bend family | Shift the middle of the path and return to the nominal planned endpoint |
| Candidate bank | Signed base-frame x/y changes at 2.5 and 5 mm requested RMS displacement: eight per family, plus original and neutral replan = 18 logical slots |
| Motion construction | Seven joint-configuration knots; GTDynamics kinematics and joint-limit factors plus tracking, proximity and smoothing objectives |
| Controller conversion | Declared robot/static-table/controller response model and constrained inverse; score and execute the same fixed commands |
| Cohorts | Excluded engineering 66990–66991; development 69000–69007 with four futures; fresh 69100–69131 with eight futures |
| Primary contrast | Frozen Foresight reconstruction minus uniform expected selection over the same 18 logical slots, averaged within source then across 32 fresh sources |
| Other comparisons | Nominal, native critic, FIERCE-inspired, each refinement family, privileged opposite-half selection and optimistic same-bank hindsight |
| Compute and checks | Completed on one L40S, 12 CPUs and 64 GiB; cumulative GPU allocation including prior attempts was 10,671 seconds of 28,800. All node gates passed before science. A separate CPU audit corrected the reference GELU implementation, preserved the original failure, and passed all unchanged checks. |

The planner constructs a kinematic reference, not a contact-rich object plan. It does not receive actual future motion, task outcomes or detector scores. The conversion uses current robot state and fixed robot/table/controller properties; it excludes object state and measured contact forces. A converged trajectory solver is not enough: the original controller must realize the intended displacement. Local verification now passes all **32 nonzero refinements and four controls**, including exact replay/order and an independent audit, under the unchanged thresholds. Earlier failed bridges remain preserved.

This pilot separates **whether the bank contains beneficial motion changes** from **whether the detector selects them**. Beating uniform selection alone is insufficient if the selected motion remains worse than nominal. Path versus endpoint differences are mechanism clues, not proof that one universal refinement family is best. The first pilot also does not isolate the benefit of GTDynamics over a simpler motion generator.

Development locks identities without retuning models, scales or selectors. Early successes stay in the utility denominator. Rejected scientific constructions use the declared exact-nominal fallback and retain their slots/reasons. Only bit-identical commands share simulation; logical multiplicity stays in uniform expectations. Eight futures are nested within each source, and intervals resample sources. Collection must be followed by node and independent local audits before scientific conclusions.

Exact implementation, failed attempts and receipts: [refinement report](reports/policy-refinement-pilot-2026-12-01/README.md), [frozen scientific configuration](configs/policy_refinement_pilot_2026-12-01.json), [original launch](reports/policy-refinement-pilot-2026-12-01/launch.json), and [current retry](reports/policy-refinement-pilot-2026-12-01/retry-launch-budget-20261206.json). The latest submitted code is fixed at `8d005843db0925ff54c25e8fca4550c6b1a4a5bb`; earlier revisions and failed attempts remain preserved. This documentation merge does not alter the submitted bundle or scientific protocol.

## How the result determines the next experiment

| Observed pattern after verification | What it suggests | Next discriminating test |
|---|---|---|
| Useful alternatives appear, but learned choices miss them | Evaluator information, supervision or support may limit selection | Hold the bank fixed; examine within-state effects and selected-action error, then test one matched input/target intervention |
| Learned choice beats both uniform and nominal | The operator and evaluator are useful together in this setting | Compare adaptive and nonadaptive search in the same bounded family under matched score-query budgets; report total planning time too |
| Both families show little observed improvement | Small lateral corrections at this time may offer little opportunity; timing, duration, recovery and finite-label noise remain alternatives | A prespecified earlier/current intervention × original/refined bank study; vary commitment duration separately if recovery is the hypothesis |
| Endpoint and bend differ | Short-horizon target choice and path shape may contribute differently | Replicate the family contrast on fresh sources with measured execution deviations; do not select the winner and confirm it on the same data |
| Higher optimized scores accompany flat or worse execution | Possible score exploitation, limited headroom or noisy measurement | Measure score-optimization gaps and selected-action optimism over fixed budgets before attributing the pattern to exploitation |
| Construction fails or motions collapse to nominal | The interface limits the intended comparison | Preserve failures and repair engineering with the same motion criteria before expanding scientific claims |

The verified pilot most directly supports the first and fourth rows: useful alternatives appear, learned selection remains inconclusive, and a secondary family/selector interaction is visible. The [implemented family diagnostic](reports/refinement-family-diagnostic-2026-12-06/RESULTS.md) now separates two sources of observed loss. Outcome-informed selection within the endpoint family improves over its learned choice by 11.33–13.28 pp across the three scorers; choosing between their two frozen family winners improves by 2.34–3.91 pp, with intervals spanning zero. Thus a gate over the existing winners alone may miss useful endpoint alternatives. These are exploratory, privileged comparisons, not new deployable methods or an additive causal decomposition. The original primary remains unchanged.

The authorized follow-up, submitted as ICE job 7603107 on December 6 at 21:46 Eastern, implements a **deployable improvement-relative-to-nominal scorer** and a matched absolute-success control, using the 40 inspected pilot states only as retrospective development. Both heads use the frozen world model's predicted features for the six candidate steps; source-heldout cross-validation selects ridge strength from a fixed grid. On 64 fresh states (69200–69263), the primary is relative-head minus nominal terminal success; relative versus matched absolute is the key secondary. All original selectors, unchanged motion families, and privileged diagnostics remain included. This replaces the earlier unlaunched diagnostic-only replication specification. [Current design and execution status](reports/relative-refinement-2026-12-06/README.md).

The [candidate-set size analysis](reports/candidate-set-size-2026-12-07/RESULTS.md) now reuses the 32 verified refinement banks with 2/6/10/14/18 logical slots, averaged over all 24 balanced expansion orders. From six to eighteen candidates, the outcome-informed reference rises from 73.83% to 78.91%, while native/Foresight/FIERCE change by −1.95/+1.76/−0.10 percentage points. All six-to-eighteen intervals include zero. This exploratory pattern distinguishes available opportunity from learned selection, without proving an adaptive-search advantage or reliable incremental size effect. The trained relative/absolute heads are excluded from their development banks. The subset rule is frozen for later fresh evaluation. The [fresh 64-state secondary analysis](reports/candidate-set-size-fresh64-2026-12-07/README.md) now has separate prepared entrypoints and an independent auditor. It requires the complete verified new cohort, preserves all earlier training/evaluation exclusions and parent primaries, and reports the old and fresh curves separately. The additional futures and subset orders do not increase the number of independent states; 64 remains a pilot for small effects.

This experiment tests whether learning paired action effects can improve selection with the existing predicted features and fixed candidate bank. It does not establish adaptive search or isolate label centering from all differences in the regression objective. Development cross-validation is weak, so the frozen recipe is retained without outcome-driven retuning. Fresh results are needed; negative and inconclusive findings remain valid. Further candidate optimization should depend on this evidence rather than simply increasing search pressure on the old scores.

## Future directions discussed but not selected for this pilot

These remain available branches of the research program. They do not change the completed experiment.

| Direction | Intuition and reason to revisit | What a useful comparison needs |
|---|---|---|
| Adaptive policy-centered search | Use the evaluator to update endpoint/bend parameters, rather than ranking a fixed set. The earlier scalar CEM pilot was an initial example. | Equal-budget nonadaptive coverage, nominal retention, fixed bounds/ties, execution outcomes and score-query/planning costs; stronger score maximization alone is insufficient |
| Broader structured motion families | Add meaningful waypoint, orientation or duration choices if lateral translations miss the needed correction. Policy samples can supply different starting motions. | Verified controller conversion, declared information access and fresh evaluation; avoid increasing perturbations until a favorable result appears |
| Simpler motion generator control | Compare GTDynamics-based construction with a direct smooth-residual generator to test whether the added motion structure earns its cost. | Match requested edits, information, command conversion and evaluator; measure achieved motion and total computation as well as success |
| Direct learned risk or value factors | Put candidate-dependent neural costs inside a GTSAM/GTDynamics optimizer instead of an outer ranking loop. | Correct cost scaling and derivatives through the action encoding, explicit constraints and comparison against the outer-search route; a fixed state alarm provides no action direction |
| Learned dynamics factors | Predict transitions or motion residuals so the planner can reason about consequences its mechanical model misses. | Separate task objective, model-error checks and held-out execution; planned future states are variables or predictions, not observed future inputs |
| Learned goal or subgoal factors | Infer a useful target from observations and let optimization connect the current motion to it. | Distinguish target-prediction quality from planning and detector effects; this changes where task guidance comes from |
| Intervention timing and commitment | Test whether earlier action or a longer committed chunk matters more, or whether later policy recovery erases the initial change. | Prespecified timing/candidate contrasts and separate duration changes; fixed task/policy and complete source denominators |
| Evaluator information and supervision | Compare state difficulty, history, candidate action, predicted consequences, progress and remaining horizon; learn action effects relative to nominal when justified. | Matched data/capacity where possible, paired repeated-future labels, conditional ordering and out-of-support checks; the existing three implementations differ in more than one component |
| Geometry and representation mechanisms | Keep our custom geometry score as a side study: why does object-relative encoding help learning? | Distinguish conditioning/optimization, parameter sharing and sample-efficiency explanations; ablations serve those predictions rather than filling a design grid |
| Alarms that trigger search or recovery | A detector without action input can decide when to invoke another decision mechanism even though it cannot rank a same-state bank. | Compare triggering policies with the recovery/search procedure and its cost held fixed, including false interventions and missed opportunities |
| Learning from verified refinements | Distill beneficial searched motions into the neural policy, or learn a proposal distribution to reduce search cost. This is the natural route toward an actor–critic or policy-improvement loop. | Train on separate records and validate fresh execution; high evaluator scores alone are not improvement labels |
| Repeated replanning and transfer | Move from one intervention to closed-loop refinement, new tasks, policies or search regions once a mechanism is supported. | Account for the changed continuation distribution and compounded errors; repeat the relevant controls rather than extrapolating a one-chunk result |
| Stronger paper fidelity and simulation throughput | Extend reference reproductions when artifacts/scale permit; revisit the discussed MuJoCo Warp/Supermimic acceleration options if simulation becomes the bottleneck. | Separate method fidelity from infrastructure; benchmark actual workload and preserve simulator/controller/replay behavior before adopting an acceleration route |

We retain the learned policy instead of making a standalone planner-plus-detector system the immediate target. Neural goal/dynamics factors could still support such a system later, but would introduce additional learning questions before the current proposal/selection interaction is understood. These alternatives are connected by the same principle: choose a formulation because it resolves a measured limitation, not merely because a tool or optimizer is available.

## H2 work using the existing data

The [H2 handoff](reports/h2-handoff-2026-12-06/README.md) supplies raw natural rollouts and candidate branches, frozen GRUs and paired/BCE critics, source code, provenance and offline CPU recipes. It supports work on the supervision axis: whether paired alternative-action outcomes improve selection under matched information, architecture and data cost. This complements the policy-centered refinement pilot, which holds its evaluators fixed.

The original loss comparison is not an established matched-cost H2 result. Natural GRUs use causal history sequences and failure targets; the compact paired critic uses two-frame/action features and success targets. A paired-GRU adapter must preserve pre-action information, and a new confirmatory evaluation needs a frozen plan and fresh sources. Historical test cohorts and their later development reclassification are documented in the handoff. No new H2 training or collection was launched by packaging these artifacts.

## Detailed records and reading

- [Mechanism plan and literature basis](reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md): POPLIN, STOMP, GPMP2, GTDynamics/GTSAM, learned factors and M1–M3 predictions. The cited work motivates ingredients; the current pilot is an adaptation.
- [Contribution assessment](reports/contribution-decision-2026-11-01/CONTRIBUTION.md): historical novelty discussion and scope; the current direction above supersedes its work ordering.
- [Research progress](RESEARCH_PROGRESS.md): chronological implementation, experiments, interpretation and execution records.
- [Latest full-bank evidence](reports/visual-fullbank-2026-11-27/INTERPRETATION.md) and [current refinement report](reports/policy-refinement-pilot-2026-12-01/README.md): both completed evidence; the family diagnostic and relative-improvement follow-up are linked above.

Code and documentation live in this Git repository. Large raw runs, models and environments remain in their recorded ignored directories; a documentation push does not constitute a backup of all raw research data.
