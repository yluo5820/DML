# Research progress and current direction

Updated: October 31, 2026, for the authorized fixed-budget full-training diagnostic. This is the living record of the project's scientific direction; the proposal and individual experiment reports remain historical records.

**Current execution status: the fixed-budget full-training study is authorized and entering execution.** Six fits reuse the 128 training banks and the original absolute/relative heads, with equal 2,000-update budgets and no early stopping. Development evaluation follows training; all fixed checkpoints and the final endpoint are retained. The prior representation study remains complete and unchanged. No old test data or new simulation will be used. See the [fixed protocol](reports/action-fixed-budget-2026-10-31/PROTOCOL.md).

## Current objective

Understand when failure information can support a useful intervention in robot behavior, and how to construct and evaluate that intervention coherently. Progress means resolving a scientific or engineering uncertainty; an immediate performance improvement is not required. The presentation has moved to next week, and the user has explicitly removed the urgency to produce a strong result from the next experiment.

The immediate work is a mechanism study, followed by small, bounded pilots. Large collections, larger networks and additional tasks should follow a justified question and a validated protocol. Use the cluster preferentially for substantial computation; local work remains appropriate for small checks. The authorized execution checks, first geometric pilot and subsequent prospective score-selection pilot are complete. See the [geometric pilot](reports/mechanism-pilot-2026-10-29/README.md), [prospective selection result](reports/score-selection-pilot-2026-10-29/README.md), and [existing-data score diagnosis](reports/score-diagnosis-2026-10-29/README.md). No CEM or new training was included. The diagnosis found no tested encoding or normalization mismatch. The next question is what representation and supervision would make the score's response to action changes reliable; a unique training cause or effective remedy has not been established.

## Clarifications supplied by the user

1. **Candidate generation is part of the method.** The objection to the old bank is not simply insufficient diversity. A collection of policy samples and unrelated handcrafted changes lacks a single intervention principle. Define the objective, admissible actions, proposal/update mechanism and computation budget. Randomized optimization can satisfy this requirement.
2. **Do not explain the problem by imitation learning alone.** Treat the base policy as a given behavioral interface. Its original training procedure is not an assumption needed to define intervention. Policy-specific behavior and available improvement still matter empirically; no method can promise to improve an already optimal action for the same objective and information.
3. **Failure prediction and useful intervention are different capabilities.** Recognizing a risky situation, comparing alternative actions, finding an improved action, and deciding whether to intervene must be evaluated separately. An alarm can be useful without providing an action ranking.
4. **Action chunks motivate structured optimization, not an arbitrary menu.** Explore a coherent search or optimization process with a literature-supported mechanism. Avoid repeated ad hoc modifications made solely because a previous result was disappointing.
5. **Use theory to identify the assumptions that experiments must test.** Do not claim that a good failure detector automatically gives useful action gradients or safe optimized actions. Do not substitute a new optimizer for evidence that its objective is meaningful.
6. **Develop gradually and consistently.** Preserve unsuccessful and inconclusive pilots. Each round should answer a named question and inform an explicit next decision. There is no requirement that the first pilot demonstrate a positive gain, produce significance or become a publishable result.

## Relationship to the original proposal

The proposal asks whether natural-rollout failure metrics select detectors that also make good same-state action decisions (H1), whether paired intervention supervision helps (H2), and whether any benefit transfers beyond the training intervention generator (H3). Those questions remain relevant. The clarification changes what counts as a convincing intervention generator and adds a prior mechanism-validation stage.

The earlier mixed action bank remains a diagnostic instrument and an end-to-end branching demonstration. It is not the default deployment algorithm. The new direction is to evaluate failure scores under a specified action-chunk optimizer, then study supervision that supports that use. Critic-guided optimization is established prior work; its mere implementation is not a novelty claim. A contribution, if supported, could concern the relationship between prediction metrics, optimization behavior and intervention supervision. The outcome of H1 need not be a disagreement, and paired supervision need not win.

| Item | What is retained or clarified |
|---|---|
| Same-state intervention, fixed continuation, terminal success and deadline | Already in the original proposal; these are retained, not newly invented contributions. |
| Candidate generation | Strengthened from a mixed diagnostic bank to a specified search space and optimization algorithm. |
| Prediction versus action utility | Retained and expanded to ask whether a score stays useful under adaptive optimization. |
| Paired supervision | Still a hypothesis, but it can be investigated without first obtaining an H1 ranking disagreement. Its comparison must follow a useful data question. |
| Generalization | Deferred until there is a coherent mechanism; task replication, new policies and new search regions are distinct claims. |
| Pace and priorities | Replaces the rushed presentation schedule with bounded pilots and evidence-driven decisions. |

Sources: [original proposal](paper/Proposal%20Template/project_proposal_final.tex), [superseded scaling draft and mechanism revision](reports/next-week-cluster-plan-2026-10-29.md).

## What the existing work establishes

The simulator pipeline supports saved-state branching and one changed action chunk followed by the frozen policy. The completed natural-detector experiment did not establish an advantage from auxiliary future prediction over the matched temporal model. The subsequent 256-episode action pilot found a positive selected-versus-nominal result for the predictive GRU within its three-policy-candidate setting, but did not establish an advantage over the temporal GRU or a general detector-ranking reversal. It does not validate continuous optimization of these scores.

The earlier small paired critic overfit and did not improve fresh-test execution. That is evidence about that implementation and data regime, not a verdict on intervention supervision generally. Results, limitations and complete numerical tables are preserved in the linked reports rather than promoted into broader claims here.

- [Natural prediction report](reports/presentation-detector-2026-10-29/RESULTS.md)
- [Exploratory action-utility report](reports/presentation-action-utility-2026-10-29/RESULTS.md)
- [Small-critic diagnosis](reports/constructive-critic-diagnosis-2026-10-29/README.md)

## Working mechanism after the review

Freeze a continuation policy pi and an episode deadline. At history h, let A0 be its nominal executable chunk. The target Q(h,A) is the probability of terminal success after executing A and then resuming pi. This defines a fixed-continuation action value. It is not interchangeable with an arbitrary novelty score, nor necessarily with the optimal value learned by an RL algorithm.

Distinguish this from q(x,A), the success probability at a fully restored simulator/controller/policy snapshot x. Independent continuations from one x estimate q, not an average over hidden states compatible with the score-visible history h. A simulator-assisted diagnostic has privileged access; its advantage cannot all be attributed to a learnable scoring error.

Use the existing frozen predictor initially as an **intervention score**, without asserting that it estimates causal Q. Useful action rankings do not require perfect probability calibration. Check its score direction, input encoding and execution correspondence explicitly.

The starting engineering proposal is a three-dimensional continuous position correction applied with one fixed smooth temporal envelope to the eight absolute commands. Keep nominal rotations and gripper commands in this initial restriction. Zero correction must reproduce A0 exactly. This is a deliberately limited search space, not a claim that position corrections cover every useful intervention. Inspect controller-imposed bounds, frames and clipping before outcomes, and distinguish them from a chosen experimental correction scale. Nominal must remain admissible. A bound rejecting nominal is a contract problem to resolve, not permission to drop an inconvenient source state. The first implementation found no configured absolute-position bounds; its 1 cm correction scale is an experimental choice, not a controller-derived safety bound.

Compare nominal, nonadaptive sampling and a minimal bounded CEM search in this same space. Their proposals follow one defined distribution and update rule; alternatives need not be samples from pi. The provisional comparison allows 16 score slots per search method, with deterministic score caching, explicit rejection limits, tie rules, a minimum spread and a nominal incumbent. Equal slot ceilings may yield different numbers of fresh calls, which must be reported. iCEM memory features, gradient methods, additional action coordinates and larger budgets are later options, not prerequisites. Exact proposed defaults and their qualifications are in the review files below.

With exact Q, choosing a chunk with higher Q improves the one-intervention conditional success probability. For an approximate Q with absolute error at most epsilon throughout the searched region, true gain for a selected chunk is at least its predicted gain minus 2 epsilon. This is a sufficient condition, not a necessary condition for useful rankings. We have no such uniform error bound. Natural AUROC, network differentiability, model agreement and a small action-space neighborhood do not supply it. Keeping nominal as an option is not a safety guarantee. Repeated interventions change the continuation policy and require a separate analysis.

## Open questions to resolve before scaling

- What is the smallest action parameterization that permits consequential changes without concealing the same arbitrary candidate choices in a new form?
- Can the search procedure find repeatable improvement within that space and a realistic budget when using simulator-based outcome estimates?
- How much measurement noise, hidden-state information and fixed-deadline effects influence that diagnostic?
- Do learned scores improve real outcomes under optimization, or does search exploit their errors?
- Which observations and training interventions support reliable action comparisons in the region searched?
- When is retaining the nominal action preferable, and how should intervention utility be distinguished from failure-alarm quality?
- Which result would justify continuing the current mechanism, collecting different data, changing the search space, or concluding that evidence is insufficient?

## Review and pilot decisions

Completed two sequential rounds, each with separate motivation, method and evidence reviewers followed by a research-lead Chair. A separate final Chair synthesized the decisions. The review stopped after round two because the remaining questions require implementation checks or observations. The review does not constitute empirical validation, and consensus is not evidence that the mechanism works.

- [Final review and proposed pilot plan](reports/mechanism-study-2026-10-29/FINAL_REVIEW.md)
- [Complete polished discussion record](reports/mechanism-study-2026-10-29/WORKSHOP.md)
- [Proposed method defaults](reports/mechanism-study-2026-10-29/06-r2-method.md), [budget and interpretation corrections](reports/mechanism-study-2026-10-29/07-r2-evidence.md), and [final round decisions](reports/mechanism-study-2026-10-29/08-r2-chair.md)

| Stage | Question | Provisional scope | What permits progress |
|---|---|---|---|
| Execution checks | Are scoring, action execution, policy continuation and randomness consistent? | Two development snapshots; at most eight rollout executions, plus software/interface checks. | Verified equivalence and documented stream behavior; repair discrepancies first. |
| Optional geometric probe | What does a prescribed slice of the correction space do at these snapshots? | Four source episodes, five corrections, eight discovery streams; nominal and selected choice reevaluated on eight fresh streams. At most 224 executions. | Interpretable effects, equality, harms or a documented measurement limit; improvement is not required. |
| Minimum search comparison | How do nonadaptive and iterative search behave under one frozen score? | Eight new development snapshots, 16 score slots per search method, eight paired evaluation streams. At most 192 executions for nominal and distinct selected choices. | Explain what was observed under this contract; no automatic move to more data or tasks. |

These are ceilings and engineering defaults, not a frozen launch protocol, a power calculation, or a promised runtime. If all stages run, the ceilings sum to 424 rollout executions; these are not 424 independent source episodes. Verified deterministic continuation makes repetitions uninformative, reducing the latter two stages to at most 20 and 24 distinct branches. Determinism must be established from the stochasticity contract, not inferred from several identical binary outcomes. Identical choices can share evaluation outcomes; stochastic discovery outcomes cannot be reused as independent reevaluation.

The geometric probe is a diagnostic slice of the continuous action map. Choose its axis, envelope and bounds before seeing branch outcomes. It does not replace the optimizer or demonstrate continuous-space performance. A positive simulator-search result is not an entry requirement for the learned-score pilot.

## Decisions and unresolved alternatives

| Observation or issue | Next decision |
|---|---|
| Replay, causal history, score/execution conversion or stream handling fails | Repair that contract; do not interpret intervention success differences. |
| Many rejected or duplicate proposals | Inspect the admissible region/proposal before attributing results to adaptive search. |
| Stochastic comparisons remain too coarse | Record the uncertainty and choose at most one justified measurement or specification revision for the next development round. No automatic repeated extension. |
| Effects are deterministic equality, harm or benefit for tested chunks | Preserve that local finding; it does not describe all actions or source episodes. |
| Selected score improves but measured outcomes do not | Record a score/outcome mismatch. Noise, missing information and ordinary score error remain alternatives; compare against matched nonadaptive search before attributing it to adaptation. |
| Either search improves execution | Limit the claim to the tested space, policy, observations and budget; use fresh episodes to check it before scaling. |
| Supervision or generalization looks worthwhile | Write the question, data-cost comparison and fresh evaluation allocation before opening that next study. Neither follows automatically from finishing a pilot. |

At the end of the review, the unresolved engineering items were physical bounds/frames and internal clipping; zero-correction equivalence; policy-memory observation cadence and cached-action disposal; exact scored/executed chunk correspondence; separation of optimizer, environment and continuation-policy randomness; fresh source-episode/stream allocations; and actual runtime measurements. The review itself did not change execution code. The subsequently authorized implementation and checks are recorded below.

No significance threshold, positive-headroom screen or presentation deadline governs progression. Choose what to do next according to what uncertainty remains and what measurement would resolve it. Cluster-first execution remains the preference once the bounded protocol is concrete; the older large-study resource estimates do not apply automatically.

## Execution-check findings, October 29

The implementation and independent reporter pass 32 focused action, runtime and evidence-audit tests. Cluster queue probes forecast an overnight start even for one CPU, so this bounded pilot uses four local CPU workers. No real cluster job was submitted.

The first simulator attempt produced exact natural-versus-restored nominal trajectories for both execution-check states, then exposed an error in the new full-snapshot checker: controller buffer objects were compared by identity. The repair compares their type and every stored field recursively, and detects a deliberately changed real ring-buffer pointer. Original source, trajectories and failure logs are preserved; the corrected checker reused those artifacts without changing actions, models, seeds or the protocol.

Both execution-check states subsequently passed; all eight planned execution-check continuations completed. Zero correction and restored nominal execution match exactly; controller goals match requested absolute positions. The policy produces identical proposals when its draw seed is repeated and different proposals under different seeds. Repeated future streams therefore remain part of the pilot; equal binary outcomes would not establish deterministic continuation. The independent auditor reconstructs the action map and seed keys and recomputes the frozen temporal scores. These findings validate the tested execution contract, not intervention effectiveness or a general safety guarantee. See [launch and execution records](reports/mechanism-pilot-2026-10-29/README.md).

## First geometric pilot findings, October 29

All four allocated development states completed, with 216 terminal executions: 160 discovery and 56 distinct fresh continuations. Eight fresh streams per source supply 32 paired comparisons; they are not 32 independent source episodes. The full cohort, frozen inputs, corrected execution bundle and raw outcomes passed independent audit. The run finished about 15 minutes after the initial local launch, including the checker repair.

The privileged discovery-selected correction achieved 20/32 fresh successes against nominal 18/32, with four rescues and two lost successes. Two source states improved descriptively; one worsened; the fourth selected nominal after all five discovery choices failed and therefore reused nominal for fresh evaluation. No population improvement or statistical significance is claimed. At the source that worsened, the discovery winner's apparent advantage reversed on fresh streams. The corresponding loss is retained, not tuned away.

The frozen temporal score preferred negative-x corrections at every pilot state. At one state, the observed discovery success counts were 2/8 for that negative full-scale choice, 6/8 for nominal and 8/8 for positive half/full-scale choices. This is a descriptive score/outcome mismatch in the prescribed slice. The score was diagnostic only: it did not choose the freshly evaluated action, and no adaptive optimizer ran. Therefore this is neither a fresh test of learned selection nor evidence of optimizer exploitation.

**Decision:** the action map has shown consequential, mixed local effects and the execution checks passed. The next useful small question is prospective frozen-score utility on fresh sources, with nominal and a matched unscored correction control. Keep geometry and models fixed. A fixed-grid argmax on the same one-dimensional map can isolate score usefulness before adding CEM; the previously proposed continuous-search comparison remains a later option. Freeze a separate protocol before that study. Do not enlarge the data, retune the radius/axis or add training solely to improve this pilot's result. No next experiment has been launched.

The all-failure source does not prove absent headroom. Shared nominal equality is forced by the selection rule, and repeated equal outcomes do not prove equal action values. The small sample, noisy discovery selection, privileged snapshot access and narrow correction slice remain limits. [Results and all paired outcomes](reports/mechanism-pilot-2026-10-29/RESULTS.md), [interpretation and evidence links](reports/mechanism-pilot-2026-10-29/README.md).

## Prospective score-selection findings, October 29

The user subsequently authorized the proposed small prospective score-selection test. Its [separate protocol and execution record](reports/score-selection-pilot-2026-10-29/README.md) fixed eight new pilot sources, the same action map and models, score selection before outcomes, and nominal plus uniform controls. This followed the earlier mismatch without pooling cohorts or retuning the geometry. Twenty-one new runtime/auditor tests passed. Both new replay-check sources passed; all eight pilot sources were eligible and complete. The independent audit passed. Collection used 167 pilot and eight preflight continuations and finished in 6 minutes 20 seconds on four local CPU workers. Correct cluster scheduling probes forecast starts around 05:04–05:05 the next morning, so no real Slurm job was submitted.

Nominal and score-selected execution each succeeded on 52/64 paired continuations; uniform selection succeeded on 48/64. The primary comparison had ten rescues and ten lost successes, with **no observed net improvement**. Repeated futures are nested within just eight independent sources. Equal totals do not imply equivalence or lack of harm. At source 27116, nominal achieved 8/8 while score selection achieved 0/8; improvements at other states offset that loss.

The learned rule selected `minus_full` everywhere. On this cohort it is exactly equivalent to applying the same largest negative-x **relative correction** to every nominal chunk; the base policy's chunk itself remains state-dependent. The difference from uniform cannot therefore demonstrate useful context-dependent scoring. The score's ordering changes neither across the easy states nor the state with concentrated harm in this tested slice.

A post-run inspection of saved member logits found disagreement about the preferred correction at four of eight states. The harmful state's ensemble margin over nominal was about 0.00206 logit units, with one member preferring the opposite direction. This is a descriptive diagnostic, not a calibrated uncertainty bound. No model member, margin threshold or intervention gate was selected from these outcomes.

**Decision:** inspect the existing normalization, action-response curves, ensemble disagreement and saved trajectories/geometry before adding CEM, new training or more simulation. Examine all states; label the harmful state as an outcome-selected diagnostic example. The evidence does not yet distinguish an encoding problem, a learned directional association, or insufficient intervention information. Preserve the primary null result and the losses. Any subsequent correction, abstention rule or supervision study needs a fixed protocol and fresh evaluation. This finding challenges the use of this frozen natural-rollout score for action selection in the tested slice, not failure detection or intervention supervision generally. No adaptive optimization ran and no further experiment has been launched.

## Existing-data score diagnosis, October 29

**Question and scope:** the user requested investigation of the persistent negative-x choice and ensemble disagreement before further experimentation. Four reproducible diagnostics inspect the existing natural data, frozen temporal models and saved pilot trajectories. There was no simulator or policy query, new rollout, model fitting, checkpoint selection, gate tuning or change to either pilot. Numerical results and provenance are in the [diagnosis report](reports/score-diagnosis-2026-10-29/README.md).

**Implementation and scale:** raw feature construction was checked across all 1,536 natural episodes. Independent normalization reconstruction from 15,096 training prefixes exactly matched all three checkpoints and actual inference buffers. Candidate x edits, action slots, sign, units, causal history, single normalization and saved logits were verified across all 12 pilot states. No tested interface discrepancy was found. Action-x scales are 65.6–69.4 mm, with no floor hits; the largest edit is 0.1455 standardized units. It nevertheless changes mean action x relative to the gripper by about 0.80 training standard deviations of that different scalar. Global marginal ranges and these scale measures establish neither adequate conditional support nor conclusive OOD. Numerical gradient checks validate derivatives of the learned score, not derivatives of physical success.

**Learned direction and disagreement:** on 256 previously evaluated natural-test histories, a score-only correction probe selected full negative x on 218 histories, rather than literally everywhere. The three members selected it on 175, 250 and 140 histories and disagreed on the preferred correction on 135/256 histories. Nominal-risk correlations were 0.803–0.893; correlations of the score change under negative x were 0.533–0.697. At harmful state 27116 the individual gains were +0.00495, +0.01001 and −0.00878, yielding the observed +0.00206 ensemble margin. The arithmetic is correct; agreement about ordinary risk does not establish agreement about interventions. These are post-hoc score probes without new corrected-action outcomes, not evidence of widespread harm or calibrated uncertainty. The score argmax equals the same negative residual on all 12 pilot inputs, but it was diagnostic only for the four geometric states. Behavioral equivalence of the evaluated score-selection rule to a constant relative correction is established on the eight prospective states.

**Data and training:** at step 40, commanded x and current gripper x correlate 0.9953, and x coordinates across chunk slots correlate strongly. The training objective predicts terminal failure on natural rollouts and has no paired alternative-action ranking target. This makes weakly constrained action dependence a plausible explanation for different members' responses to an action-only edit. A simple marginal association of negative x with success is not supported: action-x/failure correlation is only +0.0313 and single-feature AUROC is 0.5169. Natural data are not theoretically incapable of supporting useful action rankings; the evidence does not isolate a unique cause.

Step-40 ensemble AUROC falls from 0.7892 on training to 0.7227 on selection and 0.6322 on the old natural test cohort. The selected checkpoints minimize a loss averaged across steps 40/80/120, while this pilot intervenes at 40. Later AUROCs use different surviving cohorts and cannot substitute for early prediction quality or prove a time effect. All three models selected epochs 20–23 and stopped after 12 stale epochs; later training loss improved while selection loss worsened. Early stopping already mitigated visible late overfitting. More epochs, more data, a different checkpoint or reduced capacity have not been shown to fix the directional response.

**Physical consequence:** all 128 saved nominal/score trajectories from the eight prospective sources were inspected. At outcome-selected state 27116, nominal continuations retain about 12 mm gripper–can separation at absolute step 56; corrected continuations separate by 127–151 mm as the can returns near its starting height and the gripper rises. This is consistent with lost sustained transport, not proof of a particular contact/slip mechanism. The source was closer to the can with more-closed finger joints than the other states, but a phase gate is neither trained nor validated. The same fixed negative-x residual can have different physical effects at different histories.

**Decision:** the current evidence points toward a mismatch between natural failure prediction and the action comparisons needed for intervention, with representation and early generalization remaining relevant. Preserve the 52/64 versus 52/64 result and all ten lost successes. Keep the frozen detector as a prediction baseline. Do not silently flip a sign, remove a member, alter normalization, choose a margin gate or add CEM to seek a gain. The next defensible study should specify how to test action-effect supervision against matched natural supervision, control representation as a separate factor, account for outcome-data cost, and use fresh evaluation. Paired supervision is a testable proposal, not an established fix. This conclusion concerns a frozen policy and score interface; it does not depend on assuming that the policy was trained by imitation learning. No subsequent experiment has been launched.

## Proposed paired supervision pilot

The next [draft pilot plan](reports/paired-supervision-pilot-plan-2026-10-29.md) addresses the user's question about how this differs from the earlier critic. That earlier critic already used paired branches and a ranking loss. The new proposal keeps the current smooth x-correction map and temporal architecture, measures eight repeated futures per correction, and compares pointwise branch training with the same training plus an explicit loss on success differences from nominal. The principal loss comparison shares all data, inputs, initializations and stopping rules. It does not isolate which historical change explains any difference from the old MLP experiment.

The proposed allocation is 128 adaptation, 32 checkpoint-selection and 64 fresh evaluation episodes, five corrections and eight futures each, totaling 8,960 branch continuations before execution checks. This uses more repeated outcome measurement, not more independent training states than the original critic. Both adapted models inherit the same natural pretraining. A nominal-only adaptation control receives fewer outcome labels, so its comparison cannot establish equal-cost branch-data efficiency. Relative-command inputs and CEM remain separate later factors.

The primary comparison is the paired-loss model versus the matched pointwise model in fresh source-averaged success. Held-out action-difference errors, rescues/lost successes, a development-selected constant correction and split-half simulator selection provide complementary checks. A benefit must generalize beyond training states; diversity of choices or a lower training loss is not sufficient. Resource planning prioritizes cluster CPU shards, with timing conditional on a throughput check and no assumed queue availability. This is a plan for discussion, not an authorized or frozen launch protocol; no new experiment has been started.

## Paired supervision execution authorized

The user authorized the matched paired-supervision pilot on October 29. Implementation now includes the shared branch collector, three matched adaptation arms, development-selected checkpoints including epoch zero, a frozen test gate and complete paired evaluation. All 142 software tests pass, including 15 new objective, integrity and statistics checks. Fresh source allocation was checked against 3,019 prior records. The [execution record](reports/paired-supervision-2026-10-29/README.md) tracks the simulator checks and launch.

Cluster-first execution is retained. Since 4-, 16- and 32-CPU scheduling probes predict similar morning availability, the planned request is one 32-CPU job with a four-hour limit and no GPU. Limited persistent storage is handled by saving every observation/action trajectory and outcome while retaining full simulator-state traces on replay/order-check sources, plus full source snapshots everywhere eligible. This reduces expected storage without changing inputs, outcomes or comparisons. Local engineering outcomes will not be pooled with cluster learning or evaluation data. No outcome-dependent parameter or source selection is added.

The pilot is now running as ICE job **6667825**, started **20:19:35 Eastern on October 29**, with a four-hour cutoff at **00:19:35 October 30**. Initial results are estimated around **22:30–23:30**, pending the throughput measurement. The immutable compute revision is `ef6f20d8b87c1ed04202ee6d1e1d95f9b18db564`; subsequent documentation commits do not change that checkout. A completion monitor is active. The cluster dataset, model selection and test remain separate from the 53 local engineering executions.

At **20:52 Eastern**, cluster simulator preflight and the throughput gate had passed. The collector marked **35 of 128 training sources complete**, with 32 additional sources in progress; selection and test collection had not started. Mean branch time in the isolated benchmark was 9.79 seconds, and the conservative remaining-work estimate at 20:31 was 6,733 seconds, within the available budget. This is an execution-progress check, not a scientific result or a complete-cohort audit. The initial result window remains reasonable; no protocol or running-source changes were made.

At **21:51 Eastern**, all **128 training sources** were marked complete and **22 of 32 selection sources** were complete. The job remained healthy in selection-data collection. Model fitting/freezing and fresh test collection had not started, so no comparative outcome is available. The planned cohort, protocol and running source remain unchanged.

At **22:21 Eastern**, all **128 training** and **32 selection** sources were marked complete. The nine N/B/P member fits finished under the fixed selection rule, the model freeze was written, and fresh test collection was running (**30 of 64 sources complete** at the snapshot). Copies of the model-freeze and selection receipts were preserved locally during test collection for comparison in the final audit. No partial test outcome or performance conclusion is reported. The job remains healthy within its original budget.

## Paired supervision pilot findings, October 29

The authorized cluster pilot completed all **128 training, 32 selection and 64 fresh test sources**, with zero early-success exclusions and **8,983 cluster continuations**. The independent local audit passed: frozen model/data/code hashes, complete cohorts, exact replay/order checks, choices before outcomes, causal inputs, executed action maps, model inference and paired statistics. Runtime was **2 h 21 min 56 s** on 32 CPUs, with no GPU. The fixed running checkout was never changed. [Full results and evidence](reports/paired-supervision-2026-10-29/RESULTS.md).

**The added paired loss did not improve selected actions.** P and matched BCE arm B made the same choice at all 64 test states: full negative x at 63 and full positive x at one. Their parameters differ, but their observed choices and outcomes coincide: **308/512 successes (60.16%)**, versus nominal **313/512 (61.13%)**. P minus B is zero; its [0,0] bootstrap interval follows identical sampled choices and is not a population-equivalence claim. P versus nominal is **−0.98 pp [−9.57,+7.81]**, with **75 rescues and 80 lost successes**.

**The action family contains useful distinctions under privileged information.** Selecting from four simulator futures and evaluating on four different futures, then swapping halves, achieved **72.66%**, **+11.52 pp [+5.66,+17.97]** over nominal, with 74 rescues and 15 losses. This control uses additional simulator outcomes and is not a deployable learned selector or true optimum. Realized hindsight is an optimistic 83.98%. F achieved 61.72%, N 60.16%, uniform expected 58.09%, always-negative 60.16%, and the development-selected nominal constant 61.13%; all are retained in the report.

P action-difference MSE did not improve over B (+0.00002475; paired interval crosses zero), and concordance remained weak/descriptive (55.57% versus 54.66%, over 55 informative sources and 436 unequal-mean action pairs). Training difference-MSE decreased only slightly in both arms. The result does not identify a unique cause, but supports checking target fit, action representation, optimization and ensemble aggregation on existing training/selection data before expanding simulation. No post-test checkpoint or member was selected.

**Decision:** preserve the negative primary result and the losses. The execution mechanism and the information needed for better choices are distinct from the learned ability to rank actions. Keep the policy-level formulation; no claim here requires a particular policy-training method. Any representation or objective change needs a separate protocol and fresh test data. This pilot is complete; follow-up experiments have not been launched under its monitor.

## Maintenance rule

For each subsequent round record: question; fixed protocol and source revision; source episodes and outcome budget; what changed and why; observed evidence; uncertainty; decision; and the next unresolved question. Keep development, tuning and final-evaluation data distinct. Preserve earlier reports and failed attempts. Revise this document when the direction changes instead of silently rewriting historical claims.


## Presentation wrap-up and research pause — October 29, 2026

The user requested a stopping point and an updated experiment-only presentation outline for slide submission. Prepared nine main slides plus four optional backup slides, with ready-to-paste text, presenter notes, all seven natural-detection and policy-sampling baselines, complete paired-supervision controls, paper references and adaptation boundaries. Preserved the existing decks and reports. No experiment, retraining, new scientific analysis round or monitor was launched for this packet.

The presentation retains three distinct conclusions: early natural prediction is modest and auxiliary prediction has no established incremental benefit; policy-sample selection shows a limited exploratory gain on its own cohort; paired supervision does not improve the structured correction ranking. The privileged split-half simulator control identifies useful corrections on held-out futures, but does not establish a deployable learned solution. Different candidate mechanisms and test cohorts are explicitly separated.

Figures use existing audited results or the prescribed correction formula. The real simulation illustration is marked outcome-selected. Numerical copy and interval labels were checked against the saved result JSON, and new charts were visually inspected. See [packet index](reports/experiment-wrapup-2026-10-29/README.md). Any future investigation now requires the user to resume research work.

Presentation scope correction: the user has three minutes and requested four slides maximum. The current outline now uses exactly four slides: intervention setup, exploratory policy-sample selection, the latest matched-supervision null result, and the privileged simulator diagnostic with its implication. The longer outline remains reference material only. No research execution resumed.


## Research resumed and action-effect diagnosis — October 30, 2026

The user resumed the original mechanism study after slide submission. The prior presentation pause is superseded; no earlier test result or fixed compute checkout is changed. The [existing-data diagnosis](reports/paired-supervision-diagnosis-2026-10-30/README.md) uses all 128 training and 32 selection sources, excludes test outcomes, verifies read-input hashes and checks the original objectives and gradients. It took about two seconds locally.

The P ensemble's training action-effect RMS is only 0.62 percentage points, versus 32.24 points for noisy eight-future empirical effects. The difference loss's parent full-training gradient norm is 1.26–2.76% of BCE's. Individual members are also weakly action-sensitive, so ensemble cancellation alone is insufficient. Numerical differentiation converges to backprop at small steps; the initial coarse-step failure is retained. These results motivate testing optimization strength, but do not establish the unique cause or an optimal loss weight.

A [bounded loss-strength development pilot](reports/loss-strength-2026-10-30/PROTOCOL.md) compares four fixed objectives: BCE only, BCE plus difference loss at weight 1, the same at weight 32, and difference-only target fitting. Architecture, data, parents, normalization, batch ordering and stopping remain matched. All three members and all arms are retained; no old test outcome is loaded. Any later performance claim needs a fresh frozen evaluation. Cluster scheduling is checked first. A one-epoch engineering pass completed all twelve fits, and the standalone model matches the original parent predictions exactly. These engineering fits are not used for scientific model selection.


## Loss-strength development findings — October 30, 2026

All twelve fits completed under the [fixed loss-strength protocol](reports/loss-strength-2026-10-30/PROTOCOL.md). ICE’s scheduling-only probe predicted a start around 12:20 Eastern; no real cluster job was submitted. The compact local fallback took 5.46 seconds with one CPU thread, and its independent audit passed. Both original controls reproduced selected epochs and parameters closely.

Ensemble selection action-difference MSE is 0.11882507 for BCE, 0.11883053 for unit-weight paired loss, 0.11889746 for weight 32, and 0.11897979 for difference-only training. Lower is better. The primary development difference is +0.00006692, providing no gain under this training protocol. Selected predicted effect RMS remains under one percentage point in every arm. These are selection-data diagnostics, not held-out test results. All arms and members are reported in [the result record](reports/loss-strength-2026-10-30/RESULTS.md).

Decision: do not enlarge simulation or add CEM merely to compensate for the null result. Next separate target-fitting from generalization using a fixed small training subset, then compare explicit relative-action inputs with a capacity-matched absolute-action control. Hold the base policy and correction map fixed. Any new architecture, normalization or loss is a named method change, not a retroactive repair. Freeze a fresh evaluation before any later success-rate claim. No next-round training or collection is currently running.


## Action-representation study authorized — October 30, 2026

The user authorized the next existing-data representation study with matched capacity and training. Both heads receive the same frozen nominal-history context, nominal xyz chunk, and candidate xyz information. The candidate block is absolute coordinates or the explicit correction relative to nominal. Their relation is an invertible linear change of coordinates, with equal 1 cm physical scales and 11,457 trainable parameters each. A first-layer change of basis preserves the initial function, rather than claiming identical numeric weights in different coordinates. The parameterization changes training dynamics, not the function class.

A fixed 16-state training-only fitting phase (2,000 updates) precedes an independently reset 128/32 development comparison using the original unit-weight paired objective and main training settings. Both phases run for all three seeds, regardless of the fitting outcome. The common context/head architecture differs from the earlier end-to-end GRU, so only the new matched comparison isolates coordinates. Five software checks cover information equivalence, physical scale and nominal zero, initialization/capacity/chain-rule gradients, original objective parity, history guards, and isolated training-only fitting. Local single-thread execution has a ten-minute hard cap and needs no simulator or GPU.

## Action-representation findings — October 30, 2026

All 12 predeclared fits completed in 5.76 seconds on one local CPU thread, under frozen revision `e4448709b9d9a7e8312b7e80c7ae0d4d4b9e99fb`. The independent audit passed: complete 128/32 source allocation, training-only feature normalization, original parent predictions, equivalent initial functions, all checkpoint/input/source identities, phase resets, common batch orders and independently recomputed final metrics. The six training-only fits used the fixed final iterate; the six main fits followed the frozen selection rule. No old test outcomes, fresh rollouts or additional variants were used. [Full report, member results and figure](reports/action-representation-2026-10-30/RESULTS.md).

**Fitting mechanism:** after exactly 2,000 updates on the fixed 16-state subset, mean member action-difference MSE is 0.00255040 with absolute coordinates and 0.00004395 with relative coordinates, compared with 0.09619141 for zero effects. Relative final error is about 58 times smaller. Both can fit this small subset; the relative parameterization makes the matched optimizer more effective here. It has the same function class and information, so this is not added expressivity. Targets remain noisy estimates from eight futures, not true action values.

**Development behavior:** the full 128/32 comparison has ensemble selection MSE 0.11893226 versus 0.11854945, a relative-minus-absolute difference of about −0.0003828 (0.32% lower). Zero-effect MSE is 0.11889648. All three relative members have smaller selected error, but their selected epochs are 49/49/36 versus 4/4/2: identical early-stopping rules do not imply equal realized updates. Selection predicted effect RMS increases from 0.149 to 1.127 percentage points, still far below noisy empirical 34.481 points. This is reused model-selection data, so no confirmatory interval or held-out generalization claim is made.

**Ranking is not fixed:** ensemble descriptive success is 152/256 nested futures (59.375%) in both representations, versus nominal 161/256 (62.891%). These are 32 sources, not 256 independent episodes. Absolute chooses 3 nominal, 28 full negative-x, and 1 full positive-x; relative chooses full negative-x everywhere. Concordance is 43.44% versus 44.33%, over 28 informative sources and 211 unequal-mean pairs; four empirical all-action-tie states remain in the success analysis. No score ties occur among informative pairs. Stronger action sensitivity has not produced useful selection.

**Decision:** retain relative parameterization as a promising conditioning mechanism, without treating it as a proven policy-improvement method. Do not scale collection or add an optimizer on this evidence alone. Full-training target fit remains weak under the main recipe, so the residual problem cannot yet be called purely generalization. The next narrow proposed check is full-training target fitting with a fixed matched update budget, separating the training/early-stopping interaction from generalization before collecting a fresh frozen test. This follow-up has not been launched. Representation, supervision and candidate search remain separate scientific questions, and no conclusion depends on how the base policy was originally trained.

Operational note: the study and report are committed locally. Private Git synchronization is pending because the shared ICE connection expired (control socket absent); no computation depends on reconnection. Reconnect with the existing `cluster/connect.sh` helper before retrying the private push.

## Fixed-budget full-training study authorized — October 31, 2026

The user approved the next bounded check: the same two information-equivalent action representations, original initial weights and three frozen parents, now each trained on all 128 sources for exactly 2,000 full-batch updates using the prior 16-state fitting recipe. Capacity, objective, physical scales, learning rate, regularization and update counts match across representations. The 32 reused development states are evaluated only after all fits finish, at predetermined checkpoints, with update 2000 as the fixed endpoint. No early checkpoint or individual member is selected.

The aim is to separate inability to fit the full training banks under this recipe from a gap between training and development rankings. This changes several settings relative to the earlier main recipe, so any historical improvement cannot be attributed only to removing early stopping. All six fits and negative outcomes are retained. A local one-thread run has a ten-minute cap; this does not authorize fresh simulation or continuous search. [Protocol](reports/action-fixed-budget-2026-10-31/PROTOCOL.md).
