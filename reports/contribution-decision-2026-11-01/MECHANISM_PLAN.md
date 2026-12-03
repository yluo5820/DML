# Mechanism study: learned policies, action search, and failure information

Created November 1, 2026; direction agreed December 1 and status reconciled December 3, 2026. Start with the [current research plan](../../RESEARCH_PLAN.md) for the concise roadmap and deferred alternatives. This file retains the detailed design, literature and historical mechanism cards. The submitted pilot is recorded below; this documentation update launches no additional experiment.

## Current direction — December 1, 2026

The user explicitly wants an **ML + optimization hybrid**, with action candidate search central and learned policies retained. The research question is: **When does failure-related information help action search improve a learned policy, and how does the search process change which information is useful?** Candidate generation was already part of the original intervention plan; this revision makes it a primary object of study alongside the evaluator.

### Three interacting components

| Component | Initial role | What remains to be established |
|---|---|---|
| Learned policy | Supply nominal motion and task-relevant candidate seeds; continue execution after the intervention | Whether its proposals and the chosen refinement family cover beneficial alternatives. A policy prior is not a feasibility or safety certificate. |
| Structured search/optimization | Refine policy-seeded short trajectories under explicit robot-model relationships and motion costs; use a bounded adaptive or nonadaptive proposal rule | Whether structure improves executable proposals, whether adaptation adds value, and where restrictions exclude useful corrections. |
| Learned failure/action evaluator | Compare predicted consequences of executable alternatives, or guide subsequent proposals; a state-only alarm can trigger a specified search/recovery procedure | Whether it carries action-effect information and remains useful on actions selected by optimization. Failure alarms, progress scores and action values have different semantics. |

The working execution flow is **policy proposal → structured motion candidates → neural evaluation/search updates → executable chunk → frozen policy continuation**. Initially change only one short prefix. Repeated replanning changes the continuation policy and is a later question. Frozen neural policies and neural evaluators are substantial ML components; retraining the actor is not required to make the first study an ML contribution.

### Motivating formulation: refine the policy's proposed motion

The user's preferred intuition is to start from the policy's action chunk, vary a small number of meaningful motion parameters, and replan a coherent chunk around each variation. For example, a change to an intermediate tool pose or approach orientation should change the connecting trajectory consistently, rather than jittering commands independently. The learned evaluator then compares these executable refinements or guides the next refinement. This formulation now has a frozen fixed-bank pilot: both refinement families are implemented and job 7464652 is queued. The outer adaptive-search extension remains proposed.

The objective is **improvement over the policy's nominal action under a specified continuation, deadline and computation budget**. A policy output is not necessarily optimal even among its own possible samples; the mode or most likely action need not maximize terminal success. Local refinement does not guarantee a globally optimal action. A stochastic search still uses the policy when its proposals are centered on or initialized from policy behavior. Its scientific coherence comes from a defined action family, objective, constraints and update rule, not from eliminating randomness.

There are two levels of optimization in the first proposal: an inner motion solver constructs a trajectory consistent with the selected motion parameters and robot model; an outer search uses the learned evaluator to choose/update those parameters. The motion solver's task is to make a coherent refinement; its smoothness or tracking objective does not establish task success. Verify that different parameter choices produce distinct executable motions and that the solver does not simply collapse them back to the nominal plan. Preserve the original executable chunk as the nominal option, with zero-edit replay checked through the chosen interface. Keep the state/action conversion and controller identical across comparisons.

Learned factors offer a related implementation route, with several distinct meanings:

| Learned quantity | Intuitive role in optimization | Relationship to the current question |
|---|---|---|
| Dynamics or transition residual | Predict which next states are consistent with proposed states/actions | Supplies a model of consequences; needs a separate task objective. This adds model-learning uncertainty and is not the immediate priority. |
| Goal or subgoal prediction | Infer a desirable target from current observations/history and the task | Lets a planner pursue a learned target; useful, but changes the source of task guidance and is not automatically a failure-detector study. |
| Action-dependent risk/value cost | Assign preferences to candidate chunks or their predicted consequences | Closely matches the existing aim. It can move evaluator guidance from an outer search into the trajectory optimizer if the action interface and derivatives are valid. |

A learned factor can connect several time-indexed variables. Future states in an online planning graph are proposed variables or model predictions, not actual future observations available at decision time. A fixed risk number for the original motion supplies no direction for changing the action. For direct neural-cost optimization, the candidate dependence must be recomputed as variables move, with a correctly scaled residual/cost and verified derivatives through the relevant encoding. Differentiability alone does not imply informative or reliable gradients.

Plain GTSAM provides custom residual/Jacobian factors and demonstrates factor-graph trajectory optimization; GTDynamics adds robot-specific motion modeling. Tool choice follows the variables and constraints needed by this formulation. The proposed progression is policy-centered refinement with external evaluator guidance first, then direct learned risk factors if a concrete limitation of the outer search motivates them. Policy learning from verified improved motions remains a later extension. Sources: [GTSAM custom factors](https://borglab.github.io/gtsam/customfactor/), [GTSAM optimal-control example](https://borglab.github.io/gtsam/ilqrexample/). [Trajectory optimization with learned dynamics](https://arxiv.org/abs/2204.04558) is a separate relevant model-learning reference, not evidence that our current detectors are dynamics models.

GTDynamics is the preferred integration candidate. Its factor-graph formulation can express robot motion relationships, and its documented Panda application provides trajectory optimization with MuJoCo playback. That application uses soft costs, has no collision-avoidance terms and holds the fingers open; it does not supply a validated contact-rich grasping/insertion planner for DML. Other repository applications address obstacle avoidance and replanning. The DML bridge is **implemented and locally verified on all 32 nonzero refinements and four controls**, with the earlier failed bridges preserved. The queued pilot must repeat the controller and runtime gates on ICE; see the [current refinement report](../policy-refinement-pilot-2026-12-01/README.md). Documentation review supports feasibility investigation, not a performance or runtime promise. Sources: [repository](https://github.com/borglab/GTDynamics), [Panda motion planning](https://github.com/borglab/GTDynamics/blob/master/apps/motion-planning/README.md), [application inventory](https://github.com/borglab/GTDynamics/blob/master/apps/README.md).

### Evidence motivating the shift

- The completed Square-Narrow full bank contains all 128 sources × 32 policy candidates × 16 futures. It shows limited observed average selection leverage and weak learned ordering under the specified step-60 intervention. It does not isolate candidate similarity, intervention timing, continuation recovery or evaluator limitations. See the [verified interpretation](../visual-fullbank-2026-11-27/INTERPRETATION.md).
- The earlier Can correction pilot already tested score-guided optimization in one scalar coordinate. CEM37 did not establish an advantage over an equally spaced 37-point control, despite useful corrections relative to nominal. It motivates separating objective quality from search effectiveness; it does not establish that richer trajectory optimization will succeed. See the [continuous-search interpretation](../continuous-geometry-2026-11-01/INTERPRETATION.md).
- The released Mulligan method, Foresight reconstruction and FIERCE-inspired adaptation are implemented and locally verified within their recorded scopes. Their differing inputs, targets and training histories remain explicit. Fixed-bank comparisons are the first stage of the hybrid program, not three full paper reproductions or a completed mechanistic explanation.

### Concrete small pilot proposal — December 1, 2026

Status: the user subsequently authorized implementation of both families and pilot submission conditional on passing controller and feasibility checks. Engineering completed on excluded states: both families and the GTDynamics kinematic backend are implemented. The initial bridges failed; the repaired native-response conversion now passes all 32 nonzero checks and four controls under the original criteria, with exact replay/order checks and an independent audit. All earlier attempts are preserved. Scientific configuration and staging are frozen; ICE job 7464652 was submitted December 1 at 14:55 Eastern. Scientific collection is pending allocation and the node validation/runtime gates. The design below records the original proposal; see the current implementation report in `reports/policy-refinement-pilot-2026-12-01`.

**Literature basis.** POPLIN's action-space variant initializes action sequences from a policy and optimizes residuals with CEM; its learned dynamics/reward evaluation differs from our failure-score setting ([Wang and Ba, 2019, §4.1](https://arxiv.org/pdf/1906.08649)). STOMP explores correlated trajectory variations around an initial motion with cost-based updates, supporting coherent local stochastic changes rather than independent command jitter ([Kalakrishnan et al., 2011](https://whiteoak.umd.edu/roswiki/attachments/Papers%282f%29ICRA2011_Kalakrishnan/kalakrishnan_icra2011.pdf)). GPMP2 represents smooth trajectories and planning constraints in factor graphs and supports replanning ([Dong et al., RSS 2016](https://www.roboticsproceedings.org/rss12/p01.pdf)). GTDynamics' dynamics-factor-graph foundation dates to [Xie et al., 2020](https://arxiv.org/abs/2011.06194); the current web demo is not the origin of factor-graph planning. These sources support the ingredients, not the specific waypoint choices, physical scales, frozen failure evaluators, or expected success of this pilot. The study is an adaptation, not a reproduction of those algorithms.

**Fixed task and behavior.** Start with Square-Narrow/Panda so all three current evaluators can inspect the same native action interface. At step 60, use the released frozen N32 controller's selected six-command chunk as the nominal reference. Six commands at 20 Hz mean a 0.3-second intervention. Preserve the original rotation and gripper command sequences, simulator/controller, continuation N32 policy, deadline 400 and success definition. The prior 128 states remain exploratory evidence; new scientific states are disjoint. Keeping timing fixed isolates refinement but retains the known possibility that this point offers little leverage. Earlier intervention or longer commitment would be a separate declared study.

**Two refinement hypotheses.** Begin with two translation variables in the Panda base-frame x/y plane; no object goal or future object state is supplied to the planner. Both directions use the same nominal reference, robot information, magnitudes and computation ceiling.

| Family | Requested modification | Mechanistic question |
|---|---|---|
| Endpoint shift | Smoothly displace the end of the short reference motion and connect from the unchanged start | Is the local target chosen by the policy slightly wrong? |
| Path bend | Displace the middle of the reference motion but return to its original planned endpoint | Does the approach path matter even if the short-horizon rejoining target is unchanged? |

For normalized time s = k/6, use an endpoint ramp b_end(s) = 3s² − 2s³ and a midpoint bump b_bend(s) = 16s²(1−s)². These are proposed low-dimensional templates, not equations taken from the cited papers. Both start with zero correction; the bend also ends with zero correction. Normalize each basis by its RMS at the six command times. The initial proposed radii are **2.5 mm and 5 mm RMS**, with signed base-x and base-y directions at each radius: eight nonzero revisions per family. This matches requested RMS motion deviation rather than raw coefficients; requested peak deviations differ slightly (about 7.41 mm versus 7.84 mm at the larger radius). Report actual planned and executed deviations separately. There are no diagonal directions in this first bank, so its scope is local axial probes, not coverage of the continuous plane. The [schematic](../policy-refinement-pilot-2026-12-01/refinement-schematic.png) depicts one sign and axis; it is a proposal illustration, not a result.

**How GTDynamics would replan.** Build a short seven-knot robot reference including the current configuration and six command times. Warm-start it from a causal reconstruction of the policy command sequence. For each requested deformation, optimize joint configurations (and velocities if used by the selected factors) with: fixed measured start; forward-kinematic consistency; desired tool-position and nominal-orientation tracking; smooth changes relative to the nominal motion; proximity to the policy reference; and robot joint-limit handling. Use the same graph, weights and iteration limit for both families; change only the requested deformation and intended endpoint condition. Record residuals and independently check constraint violations instead of equating convergence with feasibility. The output is a coherent short robot-motion reference, subsequently converted into the exact controller commands that the evaluators will score and execution will use. This is initially **kinematic refinement**, not contact-aware object planning. Do not impose the browser demo's zero endpoint velocity or wait-until-settled playback: keep the original cadence and nominal-motion continuity.

**The main engineering uncertainty is the command bridge.** Inspection of the pinned reference environment shows OSC_POSE, base-frame delta inputs, achieved-position goal updates by default, translation input range [−1,1] mapped to ±0.05 m, and rotation mapped to ±0.5 rad. The current policy emits six 7D commands; these are not six known future tool poses. A causal nominal reference must use current proprioception, the proposed commands and a declared controller/robot approximation. It must not use the actual future nominal rollout as an inference input. The achieved-position controller means cumulatively summing deltas is only a planning approximation, not the true trajectory.

One concrete first bridge to test is feedforward residual conversion. Let d_k be the optimized tool-position offset from the causal nominal reference at knot k, expressed in the controller's base frame, with d_0 = 0. Propose u'_k,xyz = u^0_k,xyz + S⁻¹(d_k − d_(k−1)), where S is the verified translation scaling; retain the original rotation/gripper command bytes. This assumes the local effect of those additional deltas approximates the desired change in motion; tracking/contact may violate it. Verify it on excluded engineering states before interpreting the bank. It keeps the full command chunk available before execution and avoids changing to a joint-position controller or using future feedback to alter already-scored commands. The native Cartesian controller need not realize the optimizer's joint trajectory or its redundancy resolution: GTDynamics is being used as a kinematically informed Cartesian-reference generator. Check actual joint limits and orientation/position tracking independently; planned joint feasibility does not transfer automatically. If that approximation fails, a validated controller-response model or another explicitly reviewed bridge is required; do not silently reinterpret the scores as evaluations of different executed actions.

Retain the **unmodified original chunk** separately. Also retain a **zero-edit GTDynamics replan** to measure changes caused by the solver/bridge itself. Zero-edit replay through the nominal bypass must be exact; the neutral replan is allowed to differ only as a separately scored, disclosed control. Thus the union bank has at most **18 distinct chunks: original + neutral replan + 8 endpoint revisions + 8 path revisions**. Each family's bank has ten slots including the two controls. Invalid proposals use a predeclared nominal fallback, retain their slot and rejection reason, and are reported as failed construction rather than successful refinement. Do not drop their source states or rejection rates. Deduplicate only bit-identical executable chunks for simulation; retain logical slot multiplicity in uniform expectations and selection ties.

**Small staged allocation.**

| Stage | Proposed scope | Purpose |
|---|---|---|
| Engineering | Two excluded states; short exact replay/order and tracking checks | Verify robot/frame agreement, command conversion, original preservation, no clipping, distinct achieved motions, computation and output size. No scientific benefit claims. |
| Development | Eight new states × at most 18 chunks × four paired futures = at most 576 continuations | Final frozen protocol: check both directions and lock artifact identities without tuning the bridge, scales, models or selectors from development outcomes. |
| Fresh mechanism pilot | 32 different states × at most 18 chunks × eight paired futures = at most 4,608 continuations | Compare the two predeclared families and detector choices on a fully observed small bank. This is a pilot, not a powered claim about small effects or a general method ranking. |

These are maximum planning counts before engineering/order checks; exact-command deduplication can reduce executed continuations. Allocations/IDs, engineering tolerances, solver limits, rejection/fallback details, fitting-free score interfaces, bootstrap seed and throughput/storage gates are now frozen in the [scientific configuration](../../configs/policy_refinement_pilot_2026-12-01.json). The runtime cannot be inferred from counts alone: changed motion can change rollout length, and visual evaluator inference and the new planner add cost. Prioritize ICE for the substantive run after local interface checks and a measured complete-cohort gate. No additional training or policy changes are proposed. Early successes remain in the allocated utility denominator and are excluded only from conditional intervention diagnostics.

**Does the detector help?** Score the entire union bank before observing any new continuation outcomes. Primary proposal: frozen Foresight-reconstruction selection minus the uniform expected selection over the same 18 logical slots, averaged within source and then across all 32 sources. This tests that particular failure evaluator's ability to choose useful refinements. Also report its difference from unmodified nominal, because outperforming a poor uniform bank does not establish deployment improvement. Retain native min-Q and FIERCE-inspired selection as secondary comparisons using their frozen input/target conventions; evaluate each family's ten-slot bank separately as secondary mechanism diagnostics. No native Q, geometry objective or measured task outcome may be used to tune the Foresight choice.

Full-bank evaluation also permits a privileged opposite-half selector: choose with futures 100–103 and evaluate on 104–107, then reverse. Report its gap to nominal and learned choice, and optimistic same-bank hindsight separately. These procedures reveal finite-bank opportunities; they are not deployable or true oracles. Retain all successes, rescues/lost successes, improved/worsened/tied states, command changes, tie/concordance denominators, source-level paired uncertainty, score-versus-outcome changes, tracking errors, rejected/clipped/duplicate proposals and computational costs. All futures remain nested within 32 states. Family and secondary-method comparisons are exploratory; choosing a winner after seeing them requires later fresh validation.

**Decision rules.** Poor frame/command fidelity, collapsed proposals or solver violations call for engineering repair before science. If one family offers reproducibly useful alternatives but learned choices miss them, investigate evaluator action sensitivity/support rather than adding more optimizers. If learned choice improves on uniform but remains below nominal, it is not a useful policy-refinement result. If path and endpoint families behave differently, use that contrast to motivate the next family, preserving both results. If neither offers observed improvements, the conclusion is restricted to these small lateral edits at step 60; timing/duration or other motion coordinates remain alternatives. Do not increase displacement repeatedly until a favorable result appears. Comparing “which direction works best” is legitimate development exploration, but not confirmation on the same data.

Only after the decoder and score usefulness are understood should a separate adaptive-search comparison use these same two coefficients, a frozen evaluator and matched score-query budget. This first pilot tests the refinement operator and learned selection; it does **not** establish adaptive-optimizer superiority or a GTDynamics-specific advantage over a simpler generator. A direct smooth-residual generator would be the relevant later control if the latter claim becomes important.

### Proposed next sequence

1. **Verify the motion interface.** Pin a GTDynamics revision and robot assets; demonstrate a policy-initialized short trajectory through our existing action/controller interface. Verify frames, units, tool pose, nominal replay, tracking, command duration and required motion checks. Keep gripper behavior and continuation fixed initially. Measure build/runtime/storage requirements before a scientific allocation. Optimizer convergence and low kinematic residuals are not evidence of successful object interaction.
2. **Define one coherent search family.** Prefer a small number of bounded waypoint or pose refinements around policy motion over independent edits to every command. Specify the information used by the physical objective, proposal distribution, admissible actions, ties, bounds, nominal incumbent and cost accounting before new outcomes. Keeping nominal available does not guarantee a beneficial selected action.
3. **Test the refinement operator, then the search–evaluator interaction.** Start with the two-family fixed-bank pilot above so the opportunity for improvement and the value of learned selection are separately measurable. A subsequent compact design can compare nonadaptive versus adaptive search in the same trajectory family under two frozen action-dependent evaluators. The key contrast is then the adaptive-minus-nonadaptive execution gain for each evaluator, followed by their difference. This characterizes those systems; unequal evaluator histories prevent attributing the interaction to one architecture or input modality. A matched generator control is additionally needed before claiming that GTDynamics structure itself caused a gain; the first pilot need not answer all of these questions.
4. **Use measured mechanisms to guide later learning.** If search reliably discovers better actions, study learning a proposal distribution or distilling independently verified improvements into the neural policy. This asks whether learning can retain search gains with less inference cost. Train on separate development records and evaluate on fresh sources; optimizer scores alone are not improvement labels. Learned dynamics, direct neural factors/Jacobians and repeated replanning are optional later extensions, not prerequisites.

The initial interface work and protocol/resource freeze are complete; job 7464652 is submitted. Adaptive search and later learning in this sequence remain future work. The earlier/current-time × original/broader-bank proposal remains an alternative if timing becomes the decisive uncertainty; it is not the automatic next run.

### Mechanistic predictions and comparison rules

- **Useful structure:** independently measured alternatives improve over the common nominal behavior, rather than merely becoming more dispersed or introducing failures. A claim specifically about physical structure requires matched information and generator controls.
- **Useful evaluator guidance:** learned selection beats uniform selection from the same nonadaptive bank, and adaptive search can add execution gain over a nonadaptive search using the same score and parameterization. Neither condition follows from natural-rollout AUROC alone.
- **Search exploitation:** stronger search improves the predicted objective while measured execution stagnates or worsens and selected-action optimism grows. A null execution gain alone does not identify exploitation; limited opportunity or measurement noise remain alternatives.
- **Policy support tradeoff:** remaining close to policy behavior may reduce extrapolation while excluding useful corrections. A policy-distance penalty or norm threshold is an experimental restriction, not proof of data support or safety.

Hold timing, committed duration, continuation, simulator/controller, observation access and evaluation allocation fixed for the first contrast. If the planner sees object geometry, goals or contact information that controls do not see, report that information difference or equalize it; do not call it an optimizer-only advantage. Compare scores in their own units and test execution effects on a common scale. Match score-query budgets where appropriate and separately report planning work, constraint/gradient evaluations and wall time. Freeze learned decisions before evaluation outcomes; simulator-assisted diagnostics remain privileged. Paired futures are nested within source states. Preserve all attempted conditions, rescues, lost successes and inconclusive results.

The contribution target is a supported explanation of **how policy priors, motion structure, search strength and learned consequence estimates interact**. Combining an optimizer with a neural score is not by itself a novelty claim. The custom geometry method remains a useful secondary instrument, and all prior findings remain part of the evidence record.

## Historical November 1 plan

The sections below preserve the original mechanism cards, artifact-readiness observations and work sequence as recorded on November 1. Their then-current code availability, connection status and next-step statements are historical; the December 1 framing above and current progress record govern the next cycle.

## Purpose and division of effort

The main contribution target is a comparative understanding of **when failure-related scores support useful interventions, and why approaches differ**. Benchmark observations establish what needs explaining. Competing mechanisms, their distinct predictions, and discriminating evidence organize the investigation. Architecture ablations and previously untested combinations are possible tools, not the project objective.

Retain our existing custom geometry-aware score as a **secondary method and inspectable research instrument**. Preserve its selected checkpoints, paired-supervision history, and Grid-5/Uniform-37/CEM-37 results. It can illustrate or test a mechanism and can supply a constructive example if justified. Neither its improvement nor its superiority over published approaches is a condition for completing the study. Do not start a separate hyperparameter campaign for it by default.

The immediate scope is one reference-method verification and one focused mechanism cycle. Broader claims require later replication. The earlier six-cell supervision/conditioning proposal is available if a mechanism calls for it; it is not the automatic next run.

## 1. What the evidence currently allows

The verified Can pipeline provides restored robot/policy states, controlled executable corrections, fixed continuation, repeated paired futures, and source-level uncertainty. The strongest local contrast is the fresh object-centered versus absolute result, +5.76 percentage points [1.27, 10.25]. That contrast is conditional on the shared paired objective and selected models. It does not identify the learning mechanism.

Earlier paired-loss training produced identical choices to ordinary branch-outcome BCE on 64 fresh sources. The natural predictive-versus-temporal detector difference was unresolved. The continuous pilot established useful corrections relative to nominal, but not an adaptive-search advantage. These findings motivate investigation; they do not establish a universal detector-ranking reversal, search-induced harm, or a general paired-loss failure.

The five-action/eight-future banks contain coarse empirical response information. The 1,001-point continuous sweep contains only learned scores; actual continuations exist for the distinct selected actions. Do not treat it as a measured success landscape. Existing test cohorts have been inspected and may inform exploratory diagnostics, but may not become new model-selection sets or a fresh confirmation.

Sources: [contribution assessment](CONTRIBUTION.md), [label/coverage diagnosis](../label-coverage-2026-10-31/RESULTS.md), [fresh geometry results](../geometry-fresh-2026-11-01/RESULTS.md), [continuous pilot](../continuous-geometry-2026-11-01/INTERPRETATION.md).

## 2. Reference methods and fidelity

Start with a small roster chosen for distinct roles and feasible verification. Inclusion is not a promise to reproduce every complete system.

| Reference | Role | Readiness and next check |
|---|---|---|
| FAIL-Detect RND/logpZO and Diff-DAgger loss component | Existing novelty/uncertainty anchors | Our adaptations already run. Record input changes, training-data differences, calibration, and intended decision use. They are not calibrated action-value estimates by default. |
| Mulligan / HiL-IDQL | First candidate for a released action-value reference | Its repository documents learners, simulation recipes, model/data releases and verification levels. Check a pinned artifact's availability and reproduce a supported numerical or execution check before treating it as a verified baseline. |
| Foresight | Predictive-latent failure-monitor reference | The project page currently marks code TBD. Its full method is not our small predictive GRU. Keep it in the scientific comparison; a reimplementation would need its own feasibility and fidelity decision. |
| FIERCE | Paired ranking and evaluator-guided learning reference | The linked repository was checked this session and still has a preparation README. A loss adaptation or paper-based reconstruction must be labeled explicitly. |
| AD-WM | Action-discrimination and planning-error reference | The paper's linked site was inaccessible through the web tool in this check; code readiness remains unresolved, not proven absent. Its planning-facing diagnostics are prior work to build on. |
| Our geometry-aware score | Secondary custom comparison | Use the preserved model first. Do not give it additional tuning or privileged inference inputs unavailable to the comparison it is meant to support. |

Primary sources: [FAIL-Detect code](https://github.com/CXU-TRI/FAIL-Detect), [Diff-DAgger code](https://github.com/sean1295/DiffDAgger), [Mulligan release](https://github.com/ankile/mulligan), [Foresight project](https://haoranzhangumich.github.io/Forsight_web/), [FIERCE repository](https://github.com/ar-mine/FIERCE), [AD-WM paper](https://arxiv.org/html/2609.30264v2).

For the first reference check, prefer Mulligan's native simulation setting and released configuration. Its documentation distinguishes rebuilding archived results, recomputing records, re-evaluating checkpoints, and running a new campaign. These are different verification levels. Rebuilding a table is not an independent execution reproduction; reproducing a published evaluation is not a fresh generalization result. Human intervention data need not be recollected to inspect released learners. See the [reproduction guide](https://github.com/ankile/mulligan/blob/main/docs/reproduce.md).

Keep native reference evaluation separate from our Can diagnosis. Do not compare absolute success rates across different tasks or force a released policy's chunk length, action convention, return target, or training regime into our interface without an explicit adaptation. Before common comparisons, document observation availability, action units/controller, horizon/discount, timing, continuation policy, and calibration. A state-only alarm can be evaluated with a specified recovery response; inability to rank actions is not a defect in its intended alarm function.

## 3. Mechanism cards

These are proposed explanations and tests. They need not be mutually exclusive. A diagnostic association alone is insufficient causal evidence.

### M1 — state difficulty versus identifiable action effects

**Question.** When a method predicts failures accurately, what part of that signal concerns the consequences of choosing a different action?

**Competing explanations.** The method mainly detects difficult states; it carries useful action information but the natural metric obscures it; the intervention moves outside its training support; or the branch labels are too noisy for a clear comparison.

**Distinct predictions.** A difficulty-dominated score can separate source states while ordering within-source alternatives poorly. An action-sensitive score should predict signed differences within matched states where effects are repeatable. A support explanation predicts deterioration in prespecified low-support regions, rather than a uniform lack of sensitivity. A measurement-noise explanation predicts stronger agreement when evaluation futures are independently increased.

**Existing-data evidence.** Examine score variation and effect errors between and within sources; compare nominal-relative differences, tie-aware concordance, margins, and split-half repeatability. Use paired outcomes rather than treating repeated futures as independent states. Keep all prescribed actions and all sources in aggregate estimates. Source centering is a diagnostic and leaves within-source ranking unchanged. Do not infer poor support from a single Euclidean-distance threshold; the existing coverage diagnosis did not establish that explanation.

**Discriminating next test, if needed.** Freeze a correction range and observable support definition on development data, then measure predicted and actual action responses on new sources. More futures should answer a particular uncertainty question, not be the default collection change. A score-only query is not a causal effect measurement.

**What would weaken the explanation.** Reliable within-state ordering despite strong state-level variation would reject the simple claim that the model only recognizes difficult states. Failures concentrated beyond supported corrections would require a narrower explanation than a universal inability to use actions.

### M2 — where score errors occur relative to search

**Question.** Does a method's error matter most near the actions its decision rule selects, and how does that change as search expands?

**Competing explanations.** Little additional useful correction exists in the allowed family; the score misorders useful corrections; search fails to maximize the score; or more score optimization increasingly selects optimistic errors. Existing intervals do not yet establish the last explanation.

**Distinct predictions.** Optimizer failure leaves a substantial gap to a better score solution. A headroom limit produces little independently measured gain even for a simulator-assisted selector within the same family. Score failure allows measured improvements that the learned preference misses. Error exploitation predicts increasing selected-action optimism under stronger search, possibly despite modest global prediction error.

**Existing-data evidence.** Compare frozen query traces, score maxima/gaps, changed executable choices, and measured outcomes of those choices. Retain the equal-query nonadaptive control. Distinguish noisy same-bank hindsight from cross-future simulator diagnostics. A privileged simulator selector has more information than the score; its gain is not automatically an achievable learner target. The existing dense score sweep can assess optimization of the score, not physical headroom.

**Discriminating next test, if needed.** A bounded fresh response-curve study over prespecified amplitudes and search budgets, with paired future streams and separate futures for any outcome-selected diagnostic. Lock ordinary learned choices before seeing outcomes. Select sources by a fixed seed allocation, not because earlier examples show a dramatic curve. Report uncertainty near ties and include losses.

**What would weaken the explanation.** If the score is already almost maximized and selected-action error does not grow, the evidence does not support a claim that insufficient optimization or search exploitation explains the result. An inconclusive curve can also reflect inadequate measurement precision.

The general need for planning-facing diagnostics is already explicit in [AD-WM](https://arxiv.org/html/2609.30264v2). Any new contribution must be the explanation and boundary conditions established by our comparative evidence, not inventing the idea that prediction error and planning utility can differ.

### M3 — why the geometric parameterization changes learning

**Question.** What accounts for the observed coordinate-representation advantage?

**Competing explanations.** Numerical conditioning and gradient allocation; parameterization-dependent implicit regularization/generalization; or instability across initialization and checkpoint selection. In the matched geometry experiment, added input information and increased parameter count are not explanations: the transform is invertible and capacity was matched.

**Distinct predictions.** A learning-dynamics explanation should connect the divergence of function-equivalent initial models to changes in fitting action-dependent signal. A generic conditioning explanation predicts that an independently specified conditioning treatment can reproduce much of the benefit. A broader geometric generalization explanation must predict behavior on new geometric regimes beyond this treatment; it cannot be inferred from one positive test.

**Existing-data evidence.** Align saved checkpoints by update and compare action-effect errors and choices. Where artifacts permit, inspect gradients with respect to the same executable correction parameter in physical units, not incomparable encoded coordinates. Check gradients numerically. Assess member variation and the selected versus common-final-update comparisons; retain unsuccessful members and checkpoints in diagnostics. Gradient correlations alone do not prove the mechanism.

**Discriminating next test, if needed.** Specify a function-matched conditioning or optimization intervention whose predicted effect differs between explanations. Use the previous supervision-by-conditioning factorial only if it addresses those predictions; do not run it merely to populate six cells. Specify any whitening regularization and selection rule before outcomes.

**What would weaken the explanation.** If ordinary conditioning accounts for the effect, drop a geometry-specific claim. If the improvement disappears under training-set replication, report that dependence. An invertible object-centered transform does not itself establish physical equivariance or supply new observations.

## 4. Execution sequence and decision gates

| Stage | Deliverable | Gate to the next stage |
|---|---|---|
| A. Reference and evidence audit | Pinned implementation/artifact inventory; exact native versus adapted semantics; one small reference verification specification; inventory of reusable data | At least one feasible published action-value reference; any missing data/access/runtime requirements made explicit |
| B. Existing-data diagnostic notebook/report | One evidence card per mechanism with predictions, observations, uncertainty, and what remains unidentified; no new model tuning | Identify one consequential unresolved contrast with a test that can distinguish explanations |
| C. Small discriminating pilot | Frozen protocol for the selected test, then a bounded cluster run after execution authorization | Verified full cohort and an interpretable outcome, including negative or inconclusive findings |
| D. Prospective validation | Test the chosen explanation's prediction on fresh sources and a prespecified changed condition | Correctly predicted behavior within declared limits; otherwise revise or reject the explanation |

Stages A and B can proceed independently once execution is requested. Prioritize the reference audit so the project does not become another sequence of improvements to our custom score. M1/M2 are the comparative core; M3 is a particularly useful existing custom-model case. Promote M3 into the main conclusion only if it helps explain reference-method behavior or yields a replicated, scoped finding.

The first prospective contrast must be set before new outcomes. Use prior inspected cohorts for exploration only. Do not freeze a new primary result retrospectively from the mechanism that happened to look most favorable. Record every attempted diagnostic and distinguish a revised explanation from a successful prospective prediction.

## 5. Resources and scope

- Use local CPU for document/receipt inspection and small existing-data calculations. No simulator migration is needed for this phase.
- Prioritize ICE for substantial reference inference/training and fresh simulation. A first GPU job should use one H200 with a short, measured budget rather than immediately requesting the full 16-hour allowance. Freeze the actual job scope after an engineering-throughput check and storage inventory.
- For a CPU-only Can continuation study, the existing 32-core workflow is the starting resource template. Reference evaluation may instead need a GPU plus CPU simulator workers; measure which part limits throughput before allocating more cores.
- Mulligan's [compute guide](https://github.com/ankile/mulligan/blob/main/docs/compute.md) reports roughly 0.5–1.9 GPU-hours for an individual released critic-head training recipe, depending on task/hardware. These are author measurements, not an ICE runtime promise. Start with released checkpoints; do not reproduce the entire training campaign or full evaluation grids by default.
- The shared cluster connection is currently expired and remote Git sync is pending. Planning and local diagnostics do not require it. Before cluster execution, reuse the normal `cluster/connect.sh` workflow; credentials remain in the user's terminal.

No new deadline is assumed. Scope the first cycle to a reference check plus one discriminating pilot; broaden only after its result resolves or sharply defines an uncertainty. Limited time should reduce the number of questions, not silently shrink an allocated evaluation cohort.

## 6. Role of our custom method and final deliverables

Keep the custom score, all earlier negative results, and the successful geometry/nominal comparisons intact. Evaluate the preserved method under the same relevant protocol as other eligible methods. Its small size makes it useful for controlled probes, but findings on it alone must be labeled accordingly. A modification suggested by the mechanism can appear as an optional constructive demonstration, with separate development and fresh evaluation. The project's success must not depend on that modification winning.

The intended research outputs are:

1. A small trustworthy comparison with explicit implementation fidelity, information access, data and inference cost.
2. A mechanism report that distinguishes observations from explanations and validates at least one meaningful prediction—or documents why the proposed explanation failed.
3. A secondary custom-method result showing how the explanation applies to our prototype, if informative.

A comparative result, a mechanism claim, and a new-method claim are separate levels of evidence. This cycle commits to investigating the first two and preserves the third as optional.
