# Mechanism-study discussion record

## 0. Multi-expert discussion settings

Date: October 29, 2026. Two completed rounds, with an initial maximum of five. The second Chair recommended stopping because implementation checks and observations are now more useful than another general discussion. Each round used separate, sequential motivation, method and evidence reviewers followed by a separate Chair. A secretary prepared the factual brief; a fresh final Chair prepared the synthesis. Review standards emphasize careful reasoning and feasible learning, not immediate performance gains or publication pressure.

This record contains the reviewers’ polished reports and decisions, not private reasoning. Proposed pilots have not run. The latest user direction takes precedence over older scheduling and scaling plans.

Source packet: [WORKSHOP_INPUT.md](WORKSHOP_INPUT.md). Living record: [RESEARCH_PROGRESS.md](../../RESEARCH_PROGRESS.md).


---

# Canonical factual research brief

Source precedence: `WORKSHOP_INPUT.md` and the latest user clarifications govern; `RESEARCH_PROGRESS.md` is the primary living artifact. The original proposal, earlier cluster plan and completed result reports provide labeled historical context. Proposed mechanisms below are untested.

## 1. Current problem and motivation

**User priorities.** Understand when failure information supports useful intervention in robot behavior. Risk recognition, comparison of alternative actions, discovery of an improved action, and the decision to intervene are separate capabilities. A detector can remain useful as an alarm without ranking actions. The immediate objective is a mechanism study followed by small pilots; progress means resolving uncertainty, with no requirement for an immediate gain or publishable finding. This workshop launches no experiments.

The original proposal asks whether natural-rollout failure metrics identify detectors that make useful same-state action decisions. The user’s clarification adds a prior question: what coherent intervention algorithm would use these scores? The objection concerns the absence of one objective, feasible action space, proposal/update mechanism and budget, rather than insufficient candidate diversity. Base-policy training provenance is not a necessary assumption.

## 2. Current versus proposed mechanism

**Completed workflow.** The Can action pilot used reduced grip friction, one step-40 intervention and three policy-generated candidates, then resumed the frozen policy. The coordinator’s implementation check establishes an eight-step executable horizon, absolute 10D policy actions converted to position/axis-angle/gripper commands, and snapshots including policy/controller/RNG state. These actions differ from BC-RNN delta actions. The original mixed handcrafted/policy bank remains a diagnostic proposal, not the deployment specification.

**Proposed mechanism.** Freeze continuation policy π and an episode deadline. For history h and executable chunk A, define Q(h,A) as terminal-success probability after executing A and resuming π. Search an explicit feasible neighborhood containing nominal chunk A₀. The provisional optimizer is constrained CEM/iCEM-style search with temporal correlation, iterative updates, a fixed score-query budget and A₀ retained. A low-dimensional correction basis is optional. Search coordinates, rotation/gripper validity, bounds and temporal structure remain to be fixed.

The stated theoretical observation is conditional: exact Q supports choosing a better chunk; a uniform absolute score error ≤ ε would imply true gain at least predicted gain − 2ε. No such bound is established. AUROC, differentiability, model agreement and geometric proximity do not supply it. Repeated interventions change the continuation policy and require separate analysis.

## 3. Existing evidence and limits

**Completed natural-prediction study.** Supervised models used 1,024 training, 128 selection, 128 calibration and 256 fresh test episodes. At two seconds, predictive versus matched temporal GRU AUROC differed by +0.56 percentage points, with paired 95% interval [−1.45, +2.46]. This does not establish benefit from auxiliary future prediction. Novelty controls used different data and supervision, preventing a matched-data interpretation of their differences.

**Completed action pilot.** Across 256 fresh states and 768 candidate outcomes, predictive GRU selection achieved 62.89% success versus 57.03% nominal: +5.86 points, paired interval [+0.39, +11.33], with 32 rescues and 17 lost successes. Temporal GRU achieved 62.50%; predictive-minus-temporal was +0.39 points [−1.56, +2.34]. Replays and reported outcomes were independently audited.

These are exploratory, single-task observations conditional on fixed trained ensembles. Each candidate has one realized continuation, not an estimated success probability. Realized hindsight-best success of 78.13% is not a true-Q oracle. The pilot validates neither continuous optimization nor a general detector-ranking reversal. State-only/logpZO ties do not invalidate alarms. The living record also reports an earlier paired critic overfitting without fresh-test improvement; this concerns that implementation and regime. Repeated independent continuations and a generic optimizer still need implementation.

## 4. Claims and potential contribution

**Hypotheses, not findings.** H1 concerns agreement between natural-metric model selection and intervention utility. H2 concerns whether multiple same-state branches improve action comparisons relative to independent interventions under explicit resource accounting. H3 concerns transfer beyond the training intervention generator. Neither an H1 disagreement nor an H2 win is required.

The revised potential contribution concerns relationships among prediction metrics, optimization behavior and intervention supervision. Critic-guided optimization itself is established prior work, not a novelty claim. Improved fixed-bank selection alone does not establish a generally improved policy.

## 5. Unclear points

The estimand still needs an exact history/information and continuation-randomness contract. Simulator full-state access can reveal information unavailable to the detector. Hidden policy/controller state, deadline effects and repeat variability may influence comparisons. The feasible action parameterization, consequential headroom, optimizer budget, score calibration, intervention rule and stopping decisions remain open. A small neighborhood does not demonstrate training support or reliable comparisons. The old large allocations and significance-based readiness screen are historical options, not current instructions.

## 6. Possible research directions

**Proposed sequence.** First specify the action/continuation contract and validate replay plus independent continuation handling. Next examine whether the chosen space and search procedure find repeatable changes using costly simulator outcome estimates, assessed with separate future randomness. Treat this as a privileged diagnostic. Then compare frozen learned scores under nominal execution, nonadaptive sampling and iterative search with matched query budgets; compare predicted gains with actual outcomes. Only after identifying the failure mode consider supervision from that search region, pairing controls, cost accounting and later transfer studies. Preserve unsuccessful and inconclusive pilots; select subsequent work by the uncertainty resolved, not by obtaining a positive finding.


---

### Problem Motivation and Narrative Expert Round 1

#### Key Judgments

The strongest motivation is a decision problem: when does information about likely failure help choose a useful, bounded change to robot behavior? The distinction matters because an alarm and an action selector serve different purposes. The current record supports studying that transition, without assuming a particular policy-training history or requiring the next pilot to improve performance.

The immediate contribution should be clearer understanding of the conditions under which intervention is meaningful and measurable. A coherent optimizer is necessary to define the intended use of a score, but implementing one does not establish either useful scores or a novel method.

#### Main Problems / Opportunities

1. **The central question needs an explicit information boundary.** “Success after changing the action” can mean success conditional on the robot’s available history, or success from an exact simulator snapshot containing additional hidden state. These can support different claims. The proposed Q(h,A) is still underspecified in this respect. State what information defines the scientific target, what the learned score receives, and what privileged information a simulator diagnostic uses. Until then, an apparent failure of prediction could partly reflect information unavailable to the predictor.

2. **The evidence should follow the capability being tested.** The completed three-candidate pilot provides exploratory evidence about selection within that candidate setting. Its selected-versus-nominal improvement does not establish continuous optimization, a general detector-ranking reversal, or an advantage from auxiliary future prediction. Preserve this positive observation, but place it beneath a capability ladder: alarm quality; comparison of alternatives; discovery of an improved alternative; intervention choice. Each rung needs its own evidence, and success on one should not silently stand in for another.

3. **A named optimizer could prematurely become the research thesis.** CEM/iCEM is currently a proposed instrument for asking whether scores remain useful under adaptive search. The scientific question should survive a justified change of optimizer or action coordinates. Conversely, “small neighborhood” and “nominal action retained” should not become narrative assurances of reliable intervention: neither establishes accurate scoring or actual protection against harmful selection. The early study should expose these limits rather than explain disappointing results by endlessly changing the search procedure.

#### Agreements or Disagreements

There are no earlier expert outputs in this round. I agree with the brief’s separation of prediction, intervention, and policy improvement, and with preserving unsuccessful or inconclusive pilots. I would resist stating “failure detectors guide policy improvement” as a present finding. The defensible formulation is a question about one intervention followed by a fixed continuation. Repeated intervention and broad policy improvement remain later questions.

#### Concrete Recommendations

- Lead with: “We study when failure-related scores support choosing a better action chunk under a specified continuation policy. Initial pilots separate available improvement, search behavior, and score validity.”
- Maintain a compact claim ledger linking each statement to its setting, evidence, and unresolved alternative explanation. Label the existing candidate-selection result separately from all proposed optimization results.
- Give every pilot an interpretation before execution. Failure to find repeatable action effects leaves space, search, budget, and measurement unresolved; it does not refute failure information. Simulator-estimated improvement followed by poor learned-score selection motivates examining score errors. Successful learned selection supports only the tested contract. Uncertain estimates call for better measurement, without forcing a directional conclusion.


---

### Method Design and Mechanism Expert Round 1

#### Key Judgments

The first method contribution should be a well-defined intervention experiment. A coherent action map and continuation contract matter before choosing CEM. Simulator rollouts can diagnose whether that experiment has measurable action effects; they cannot automatically certify either the learned score or an optimizer.

#### Main Problems / Opportunities

1. **Define two targets and one execution contract.** Let x contain the restored physical, controller, and policy state; let h contain only information available to the score. Define q(x,A) as success probability under the specified future randomness, and Q(h,A) as its average over states compatible with h. Repeating branches from one x estimates q, not Q. Specify the intervention start, exactly eight executed commands, fixed episode deadline, termination rule, and continuation restart. Policy memory must incorporate the observations actually produced by the intervention under an explicit update schedule; cached nominal actions and diffusion samples require a stated retain/discard rule. Nominal execution must follow the same protocol. Otherwise the treatment changes more than A.

2. **Separate replay randomness from evaluation randomness.** Exact replay restores every recorded random state. Independent repetitions restore the same nonrandom snapshot but assign a new, documented future random stream. Separate proposal randomness from continuation and environment randomness. Within a repetition, shared random draws across candidates can improve comparison precision when the coupling is implemented consistently; repetitions must use independent streams. Verify which stochastic sources actually affect outcomes. If continuation and dynamics are deterministic, repeated identical branches contain no additional information, and injecting noise would define a different target. These are implementation requirements, not currently established capabilities.

3. **Choose an interpretable executable space before a general optimizer.** A proposed first space is a three-parameter Cartesian correction to the absolute position commands: p_j(z)=p_j(0)+b_j z, with one fixed smooth temporal envelope b across the eight steps. Keep nominal rotations and gripper commands initially; bound z and reject chunks violating prespecified workspace or command-change constraints. The zero vector exactly recovers nominal execution. This is a coherent restriction of the control problem, not evidence that rotation or grasp timing is unimportant. Choose the envelope and bounds from controller semantics before inspecting outcomes. Do not perturb the raw 6D rotation representation or silently apply BC-RNN delta-action conventions.

4. **Binary simulator scores may offer almost no optimization signal.** With a few continuations, many candidates will have identical estimated success; selecting the largest estimate also selects favorable noise. CEM updates can therefore collapse around arbitrary elites. Begin with a fixed geometric probe and inspect ties, repeat variability, and action-dependent outcomes. If an iterative search is later justified, predefine tie handling, sampling budget, and independent reevaluation. Dense progress measurements can explain failures, but replacing terminal success with them changes the objective and requires separate validation.

#### Agreements or Disagreements

I agree with the narrative reviewer’s information boundary and capability ladder. I extend its warning about optimizer dogma: simulator-estimated search should not become a compulsory “oracle passes first” gate. Failure to find improvement can reflect limited space, sparse feedback, or insufficient budget; it does not establish absent headroom. Retaining nominal execution only provides an option, not protection from scoring error.

#### Concrete Recommendations

Propose four development snapshots selected without branch outcomes. After replay and randomness checks, examine five prespecified corrections along one geometrically justified axis, using eight paired future streams when stochasticity exists. Independently reevaluate nominal and the discovery-selected action with eight fresh streams. This 224-continuation diagnostic addresses mechanism questions. Record whether it resolves execution correctness, measurable action effects, or neither. Then choose between broader coordinates, better measurement, or learned-score comparisons; no positive gain is required.


---

### Experimental Design and Evidence-Chain Expert Round 1

#### Key Judgments

The immediate evidence gap is whether the execution contract produces interpretable action comparisons. A small pilot can resolve replay correctness, outcome variability, or score exploitation without demonstrating improvement. Budgets below are proposed starting allocations for diagnosis, not power calculations or performance gates.

#### Main Problems / Opportunities

1. **Sparse success labels limit what search can learn.** Eight continuations yield estimates spaced by 0.125; all-success or all-failure candidates can dominate a small probe. Report candidate tie frequency, within-snapshot outcome differences, and continuation variability. Break selection ties by retaining nominal when tied, otherwise using a fixed order. For iterative terminal-outcome search, specify elite tie handling and avoid collapsing the search distribution on arbitrary ties. Dense trajectory measurements may explain unchanged outcomes but cannot substitute for terminal success without redefining the question.

2. **Selection exploits randomness as well as learned-score error.** Reusing a finite continuation set throughout search defines an empirical objective that an optimizer can overfit. Independently reevaluate the selected chunk and nominal with fresh continuation streams; discovery maxima are not oracle values. Even successful reevaluation remains conditional on the tested snapshots and action space. More repetitions improve estimation at those snapshots; they do not create more independent episodes.

3. **The information boundary changes the interpretation.** I support the method reviewer's distinction between q(x,A) and Q(h,A). Pairing alternatives at the same full snapshot removes between-state differences from that local comparison, but repeated continuations do not average over hidden states compatible with h. Apparent score errors may include unavailable controller or policy information. Record which relevant state is hidden; diagnosing its contribution later requires variation across snapshots or an explicitly privileged predictor, rather than simply adding repeats.

#### Agreements or Disagreements

I agree with the narrative reviewer's capability ladder and claim ledger, and with the method reviewer's geometric probe before terminal-outcome optimization. I endorse its 224-continuation example as a bounded development pilot, with one qualification: four snapshots cannot establish population headroom or its absence. I also agree that simulator improvement must not become a mandatory gate. The next stage should depend on what became measurable, including interpretable negative results.

#### Concrete Recommendations

**Pilot 0 — Is execution comparable?** Use two development snapshots and replay nominal twice from each: four executions. Verify identical commands, continuation-memory handling, termination and outcomes under exact replay. Test independent-stream assignment separately at the implementation boundary. If the intended system is deterministic, do not manufacture randomness; subsequent duplicate executions add no probability information. Repair contract failures before interpreting action effects.

**Pilot 1 — Does this restricted intervention produce observable effects?** Adopt the method reviewer's four snapshots, selected without branch outcomes, five fixed corrections including nominal, and eight paired independent continuation streams: 160 executions. Freeze each snapshot's discovery-selected action, then evaluate it and nominal with eight fresh streams: 64 more. Preserve the full outcome matrix. If effects remain unresolved, choose one justified change—measurement budget, coordinates, or intervention timing—and label it development. If all results tie, report insufficient resolution or inconsequential probes; do not infer no feasible improvement.

**Pilot 2 — Does adaptation exploit a frozen learned score?** On eight new development snapshots, compare nominal, nonadaptive sampling, and iterative search with a provisional equal budget of 16 learned-score queries, including nominal, for each search method. Freeze choices before eight paired evaluation streams: at most 192 executions. Examine predicted versus realized gains and harmful selections. This diagnoses the tested search behavior; it cannot establish generalization or isolate all causes of failure.

Keep a separate cost ledger: score calls, simulator executions, simulated steps, and elapsed time. Matched learned-score queries do not make simulator-assisted search equally costly; defer paired-supervision comparisons until their resource question is explicit. All three pilots permit adaptive development. After choices stabilize, reserve untouched source episodes and continuation streams for evaluation, size that study around remaining uncertainty, and keep its outcomes out of further tuning. No significance threshold determines progression.


---

### Chair Summary Round 1

#### Consensus

The study should test when failure-related scores support a bounded action change followed by a fixed continuation. Alarm quality, action comparison, search, and intervention utility require separate evidence. The existing three-candidate result remains exploratory evidence in its own setting.

Adopt the distinction between full-snapshot value q(x,A) and history-conditioned value Q(h,A). Repetitions from one restored snapshot estimate the former; they do not average over hidden states compatible with the score’s history. Exact replay and independent future-stream evaluation are different protocols. Neither independence nor meaningful stochasticity has yet been verified.

#### Remaining Disagreements / Uncertainty

The geometric probe does not contradict rejecting ad hoc candidate menus, provided it is explicitly a diagnostic slice of a specified action map. Five points chosen by fixed geometry can test execution and local sensitivity. They cannot become the final intervention algorithm by relabeling selection as optimization, and their axis, envelope, and bounds need a controller-based justification before outcomes are inspected.

The proposed four snapshots and 224 continuations are not exclusively engineering work: they may reveal conditional action effects, ties, or discovery-selection bias at those snapshots. Their primary role is development and mechanism diagnosis. They cannot establish population headroom, its absence, or a generally useful optimizer. The count is a provisional resource ceiling, not a power calculation; deterministic continuations would make duplicate runs uninformative.

The minimum optimizer comparison remains underspecified. Naming CEM/iCEM and assigning 16 queries does not define initialization, updates, admissibility, ties, or the final intervention rule.

#### Highest-Priority Directions

First, settle the execution contract: eight commands, fixed deadline, termination, actual-observation updates to policy memory, cached-action handling, score-visible information, and randomness streams. Nominal and changed chunks must follow the same contract. Correctness is a prerequisite for interpreting outcomes; positive improvement is not.

Second, retain the bounded geometric probe as an optional diagnostic, with fresh reevaluation of discovery-selected actions. Record effects and uncertainty without treating its maximum as an oracle. A null or tied result should trigger one justified measurement or specification decision, not an open-ended search for favorable settings.

Third, define a minimum learned-score comparison: nominal execution, one nonadaptive batch, and iterative search over the same constrained correction space, using the same frozen score and query budget. A bounded CEM implementation is sufficient initially; iCEM features are optional. Specify the initial distribution, iteration allocation, elite/update rule, minimum spread, tie behavior, and nominal-retention rule before execution. Report selection harms and predicted versus realized gains. Nominal retention does not certify safety. Simulator-guided improvement is not an entry requirement. Defer supervision comparisons, extra tasks, and large collections.

#### Next-Round Focus

1. What exact execution and randomness contract makes changing A the interpretable treatment, including the deterministic-system case?
2. What single action-map specification justifies the diagnostic slice and minimum optimizer comparison, and what complete search/update/selection rules should be frozen?
3. What outcomes from the small pilots distinguish execution failure, unresolved measurement, local action effects, and score exploitation, and what bounded next decision follows each without requiring positive headroom?

#### Early-Stop Recommendation

Continue to Round 2. The conceptual boundary is clearer, but the executable specification and outcome-to-decision rules still require resolution.

EARLY_STOP: no


---

### Problem Motivation and Narrative Expert Round 2

#### Key Judgments

Adopt the Chair’s distinction: the one-dimensional probe is coherent as a diagnostic slice of one declared action map. It becomes another ad hoc menu if its axis, amplitudes, or timing are repeatedly changed to obtain improvement. It examines execution and conditional action sensitivity; it cannot demonstrate a general intervention algorithm.

The scientific question is whether failure-related information supports useful action comparisons under a fixed continuation contract. CEM is a proposed instrument for testing adaptation to a score. Neither CEM succeeding nor a different optimizer being preferable changes that question.

#### Main Problems / Opportunities

**Make the slice inherit its justification.** Use the proposed absolute-position correction map with a fixed temporal envelope; preserve nominal rotation and gripper commands. Define bounds from controller constraints and choose the probe axis from a stated geometric hypothesis before branch outcomes. Five prescribed positions then sample one interpretable family. They do not establish coverage, training support, or the best feasible action. Without that justification, the slice remains provisional rather than principled merely because it has one dimension.

**Name the target before naming the model.** A failure predictor trained on natural continuations need not estimate failure after substituting a chunk. Using its complement as a search score does not establish that it estimates fixed-continuation action value. Describe it as a candidate intervention score until comparisons support that interpretation. Also distinguish full-snapshot q from history-conditioned Q: fresh repetitions at one snapshot cannot remove the predictor’s missing-information problem.

**Make absence of improvement interpretable at the tested resolution.** Correct execution plus deterministic equal outcomes establishes equality for the tested chunks at those snapshots. With stochastic outcomes, ties among coarse estimates establish much less. Sufficiently precise comparisons can exclude specified gains for tested alternatives; they cannot establish absent headroom throughout the continuous space or across episodes. Changed trajectories with unchanged terminal outcomes still reveal sensitivity, while leaving terminal utility unresolved at the available precision.

#### Agreements or Disagreements

I agree that execution correctness is required and simulator-discovered improvement is not. I qualify the evidence reviewer’s “score exploitation” label: predicted gains without corresponding outcome gains establish a mismatch under the tested search. Evaluation noise, hidden information, and ordinary score error remain explanations; attributing the mismatch specifically to adaptation requires the matched nonadaptive comparison.

#### Concrete Recommendations

1. Freeze one execution contract for nominal and changed chunks: eight commands, deadline, termination, actual-observation memory updates, cache handling, visible information, and verified future-randomness handling. Deterministic systems need no manufactured repetitions.
2. Freeze the action map and complete search rules before testing. Initialization, updates, admissibility, ties, minimum spread, budget, and final selection make CEM an algorithm; its name alone does not. Keep the probe explicitly separate from optimizer evaluation.
3. Assign bounded decisions: repair execution discrepancies; choose one justified measurement change for unresolved comparisons; record interpretable local effects, including harms or equality; compare frozen scores once outcomes are interpretable. No positive-gain gate, repeated search for favorable settings, or new supervision program is needed now.


---

### Method Design and Mechanism Expert Round 2

#### Key Judgments

The Chair’s questions can be resolved with one restricted action family and a fully specified comparison. The following is a **proposed engineering specification**, not an established implementation or optimal design. Its purpose is interpretable scientific learning; positive headroom is unnecessary.

#### Main Problems / Opportunities

**1. Execution and randomness contract.** At a chunk boundary, ingest the current observation once, generate nominal A₀ once, and retain the resulting policy memory. Fork alternatives from that same physical/controller state and policy memory. Execute eight absolute position/rotation/gripper commands, one per control step, stopping early only for the common termination rule. Preserve the original episode deadline; admit start times with eight steps remaining. After each step, append the actual returned observation, and executed action if required, exactly once. Advance policy memory through an observation-ingestion operation without generating replacement commands. Discard any remaining cached chunk after intervention; request fresh continuation actions from actual history. Nominal follows this identical protocol. Verify that this observation-ingestion schedule matches the backend before freezing it; otherwise specify its supported cadence explicitly and test nominal equivalence.

Exact replay restores recorded random states. Repeated evaluation restores the same nonrandom snapshot and assigns independently seeded future environment and policy streams, separate from optimizer proposal randomness. Pair candidates using the same stream identifiers within each repetition; verify the coupling rather than assuming identical seeds guarantee aligned draws. Keep reevaluation streams separate from discovery. If dynamics and continuation are deterministic, evaluate each distinct branch once: duplicates add no probability information. These branches measure q(x,A), not the hidden-state average Q(h,A).

**2. One map and score interface.** Use z∈[−1,1]³ and pⱼ(z)=pⱼ⁰+bⱼDz, j=1,…,8, where bⱼ=sin²(πj/9), D contains three physical displacement limits, and rotations/gripper remain nominal. This smooth, fixed envelope defines a three-dimensional continuous correction; z=0 recovers A₀. The diagnostic slice is z=αeₖ with α∈{−1,−½,0,½,1}; select axis k from a geometric hypothesis before outcomes.

The score receives the same permitted history h and the complete candidate eight-by-ten absolute policy representation, with the model’s frozen coordinate order, rotation encoding, and normalization. Preserve nominal rotation encodings instead of perturbing them. Declare any required deterministic adapter before testing; an incompatible checkpoint is an interface gap, not permission to invent a new trained scorer. A history-only score cannot rank these candidates. Call the output an intervention score: useful ranking requires neither probability calibration nor the unproven uniform-error bound.

**3. Complete bounded comparison.** Provisional defaults: 16 score queries per method, including A₀. Nonadaptive sampling uses 15 draws from N(0,0.5²I), restricted to the admissible region. CEM uses three batches of five, starting from that same distribution. Its first batch can share proposal draws with the nonadaptive method. Each update uses that batch plus the cached incumbent; two elite units determine weighted mean and diagonal variance. Candidates tied at the elite boundary share fractional weight. Skip updates when all pool scores tie. Blend old and elite means/variances with weight 0.5; clamp coordinate standard deviations to [0.1,1]. Update after batches one and two only. Nonfinite scores stop the comparison as an interface failure.

Reject inadmissible proposals without scoring; cap attempts at 100 per slot, then use cached nominal as that slot’s fallback. Record failures and actual queries; both methods have the same cap, without pretending failed proposals are fresh information. Reject nonfinite commands, workspace violations and prescribed command-change violations; do not silently clip. Retain the best scored incumbent, initialized to nominal; replace only on strict score improvement, resolving other ties by earliest proposal. Execute that incumbent without further tuning.

#### Agreements or Disagreements

I agree with Round 2 narrative: a predicted/observed mismatch alone does not establish adaptive exploitation. The matched nonadaptive comparison is necessary. Nominal retention supplies a fallback, not a safety guarantee.

#### Concrete Recommendations

Before freezing, inspect controller units, frames, workspace/command limits, internal clipping, conversion consistency, and policy-memory/cache semantics. Set D and admissibility from those findings; no defensible centimeter limits are established here. Repair execution discrepancies; for unresolved outcomes choose one measurement change; retain local effects or equality; investigate adaptation only through matched comparisons. None requires a positive gain.


---

### Experimental Design and Evidence-Chain Expert Round 2

#### Key Judgments

The method defines a minimal comparison: nominal execution, one nonadaptive batch, and bounded CEM using one frozen intervention score. Adopt it provisionally. The geometric probe remains optional; simulator-discovered improvement is unnecessary. Progress means resolving execution, measurement, or score validity, without a performance or significance gate.

#### Main Problems / Opportunities

**Budget equality needs precise language.** Allocate 16 score slots per method per snapshot: one nominal plus 15 proposal slots. Charge nominal once to each method even when its computation is shared. Share the first batch’s proposal stream. Invalid proposals receive no score; allow at most 100 attempts per slot, then fill it with cached nominal. Exact duplicate model inputs use cached scores and consume their allocated slot; do not replenish them. Deduplicate the CEM elite pool so repeated fallbacks cannot acquire extra elite weight. Freeze deterministic scoring; otherwise caching needs a different contract.

Thus these are equal allocation ceilings, potentially unequal numbers of fresh scores. Log slots, unique calls, cache hits, invalid draws, exhausted slots, simulator executions, simulated steps and elapsed time separately. Frequent rejection or duplication identifies a proposal/admissibility problem and weakens an interpretation specifically about adaptation.

**Mismatch is not proof of exploitation.** Higher selected scores with lower observed success can reflect evaluation noise, hidden information, ordinary score error or adaptation. Compare CEM against its matched nonadaptive counterpart, inspecting predicted score changes, paired outcome differences and harms. Scores are not established probabilities: their numerical gains need not equal success-rate gains. Even a larger CEM mismatch on this tiny cohort only motivates an adaptation-specific hypothesis. A single proposal seed per snapshot also leaves optimizer variability unresolved.

#### Agreements or Disagreements

I support the Chair’s correctness prerequisite and the narrative reviewer’s qualified interpretation of deterministic equality. I revise my Round 1 “224/192 continuations” into maximum counts after deduplication. I also expand the replay ceiling explicitly to account for stream checks. The verified 127-feature interface reduces dimensional uncertainty; it does not validate the new correction adapter, causal-history handling or continuation semantics.

#### Concrete Recommendations

**Pilot 0 — execution contract, at most eight runs.** Select two development snapshots without branch outcomes. Replay nominal twice each: four runs, checked against the recorded source trajectory as well as each other. Allow two additional independently assigned future streams per snapshot: four more runs. Verify stream assignment and coupling directly; equal outcomes alone cannot establish determinism. Repair any contract discrepancy before interpreting interventions.

**Pilot 1 — optional geometric diagnostic, at most 224 runs.** Use four snapshots from distinct development episodes, five prescribed corrections including nominal, and eight paired discovery streams: at most 160 runs. Freeze each discovery-selected choice using nominal-first ties, then evaluate it and nominal on eight fresh streams: at most 64 runs. If selection equals nominal, execute that branch once per fresh stream and reuse its result for both labels. Never reuse stochastic discovery outcomes as independent reevaluation. Under a verified deterministic contract, evaluate each distinct branch once, at most 20 runs; repeated reevaluation adds no information.

**Pilot 2 — the single minimal comparison, at most 192 runs.** On eight new development snapshots, run the two searches, freeze their choices, then evaluate nominal and distinct choices on eight paired streams unavailable to search. This permits 256 allocated score slots; shared inputs reduce actual calls. Reuse outcomes whenever methods choose the same executable branch. Deterministic execution needs at most 24 runs. Eight repetitions estimate snapshot-specific values; eight snapshots cannot establish population effects or reliably distinguish small gains.

All allocations and search defaults are provisional ceilings. Before freezing, inspect controller bounds, clipping, adapter consistency, memory/cache cadence and randomness. Execution failure implies repair; unresolved stochastic comparisons permit one justified measurement change; deterministic equality or local harms are retained findings; interpretable effects permit the score comparison. A CEM-specific mismatch motivates targeted diagnosis, while either method’s success supports only this contract. Neither outcome starts a supervision campaign automatically.


---

### Chair Summary Round 2

#### Consensus

The conceptual review can stop after two rounds. The question is sufficiently precise: when can a frozen failure-related score support a bounded action change followed by a specified continuation? Alarm quality, candidate comparison, adaptive search and intervention utility remain separate capabilities. Existing results concern the earlier three-candidate setting; none validates the proposed optimizer.

Adopt the restricted three-dimensional position-correction map as the starting engineering proposal, with nominal rotation and gripper retained. The optional five-point probe is a diagnostic slice of that map. The minimum algorithm comparison is nominal execution, nonadaptive sampling and bounded CEM. Neither simulator-discovered improvement nor a significance threshold is required for progression. Repeated branches estimate full-snapshot q(x,A), not history-conditioned Q(h,A).

#### Remaining Disagreements / Uncertainty

The substantive disagreements are resolved with qualifications. The geometric probe is coherent only when its axis and bounds have an outcome-independent justification; it is not the intervention algorithm. A score/outcome mismatch is not proof of adaptive exploitation. A matched nonadaptive comparison can motivate that hypothesis, while noise, missing information, ordinary score error and optimizer variability remain alternatives.

The proposed algorithm is concrete enough to implement, but the launch protocol is not frozen. Controller units, frames, limits, internal clipping, correction conversion, policy-memory cadence and future-stream handling still require inspection. The verified 127-feature input does not validate the new adapter or causal-history handling. Determinism, consequential action effects and useful score rankings remain empirical questions.

#### Highest-Priority Directions

1. **Resolve preflight implementation choices.** Fix physical displacement limits and admissibility from controller semantics, checking scored versus executed chunks. Specify supported observation ingestion, cached-action disposal, termination and the unchanged deadline; nominal must obey the same contract. Freeze deterministic score evaluation, its direction, normalization and visible history. Separate proposal, environment and policy randomness; define and verify candidate coupling and independent reevaluation. Exact replay must also match the recorded source trajectory. Repair discrepancies before interpreting interventions.

2. **Freeze one versioned pilot protocol after those checks.** Adopt Round 2 search defaults provisionally, including rejection limits, nominal retention, fractional elite-boundary ties and cached duplicates. Deduplicate the elite pool; skip an update with fewer than two distinct inputs, as well as when all scores tie. Record the weighted variance convention. Sixteen allocated score slots per method are equal ceilings, not necessarily equal fresh calls. Keep slots, calls, duplicates, invalid draws and execution costs separate.

3. **Use bounded pilots to resolve uncertainty.** Retain provisional ceilings of eight execution-contract runs, 224 optional diagnostic runs and 192 optimizer-comparison runs. These are resource caps, not power calculations or permission to keep expanding. Verified deterministic execution reduces the latter ceilings to 20 and 24 distinct branches. Reuse identical branches appropriately; never relabel stochastic discovery outcomes as independent reevaluation. Preserve harms, equality and inconclusive comparisons. One justified measurement or specification change may follow unresolved results; document its reason before another development run.

#### Next-Round Focus

No third conceptual round is needed. The next review should examine a completed preflight record and, subsequently, bounded pilot evidence: execution equivalence; observable local effects or measurement limits; and the frozen-score comparison. Reopen only the assumption contradicted by that evidence. Defer new supervision, additional tasks and larger collections. Reserve untouched episodes and streams for later evaluation once development choices stabilize.

#### Early-Stop Recommendation

Stop conceptual polishing now. The remaining uncertainties require implementation checks or observations, rather than another general debate. This decision approves a research direction, not empirical claims or a frozen launch specification. No new experiments were launched in this review.

EARLY_STOP: yes

---

## Final · Chair Recommendations

### 1. Research Status Summary

The objective is gradual understanding of when failure information supports useful intervention, followed by small pilots. Immediate improvement, significance and publication readiness are not requirements.

**Completed evidence:** the natural-prediction study did not establish an auxiliary-future-prediction advantage over the matched temporal GRU: two-second AUROC difference +0.56 percentage points, paired 95% interval [−1.45, +2.46]. The exploratory Can pilot used reduced friction, one intervention at step 40, three policy-generated candidates and fixed continuation. Across 256 fresh states, predictive-GRU selection achieved 62.89% success versus 57.03% nominal, with 32 rescues and 17 lost successes. Its +0.39-point advantage over temporal-GRU selection was unresolved. These findings concern that candidate setting and fixed trained ensembles. One realized continuation per candidate does not estimate its success probability; hindsight-best outcomes are not true-value oracles. See the [canonical evidence brief](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/00-brief.md).

**Unimplemented work:** independent continuation repetitions, the correction adapter and generic optimizer are not established capabilities. This review supplies decisions and provisional specifications, not new empirical validation.

### 2. Multi-Expert Discussion Settings

The workshop used a neutral secretary brief, then two genuine sequential rounds: narrative → method → evidence → Chair, followed by this separate synthesis. The maximum was five rounds. Scrutiny focused on reasoning, evidence and feasibility; the research-lead Chair converged on decisions without demanding positive results. Round 1 requested sharper execution and algorithm contracts. [Round 2](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/08-r2-chair.md) returned `EARLY_STOP: yes`. Polished specialist outputs preserve the discussion and qualifications.

### 3. Expert Consensus

Failure recognition, alternative-action comparison, action discovery and intervention choice require distinct evidence. A useful alarm need not rank actions. Base-policy training provenance is not an assumption of the intervention problem.

Adopt one restricted continuous correction family, an optional geometric diagnostic slice and a minimal comparison of nominal execution, nonadaptive sampling and bounded CEM. CEM is an instrument, not novelty. Neither simulator-discovered improvement nor a significance threshold gates progression. Nominal retention provides a fallback, not a safety guarantee. One changed chunk followed by a frozen policy does not establish repeated-intervention policy improvement.

### 4. Key Disagreements and Uncertainty

The main disagreements resolved through qualifications. Five prescribed geometric points are coherent as a diagnostic slice when their axis and bounds have an outcome-independent justification; they are not the intervention algorithm. Repeatedly changing them to obtain gains would undermine that justification.

A predicted/observed mismatch alone does not establish adaptive exploitation: evaluation noise, unavailable state information and ordinary score error remain explanations. The matched nonadaptive comparison can motivate an adaptation-specific hypothesis, without settling it on this small cohort.

Open implementation questions include controller units, frames, limits, clipping, scored/executed consistency, policy-memory cadence, cache handling and future-stream coupling. The verified 127-feature input establishes dimensions, not adapter validity. Actual displacement limits must follow code/controller preflight; none is justified here.

### 5. Chair's Final Judgment

Stop general conceptual debate now. The question and bounded path are sufficiently clear; further progress requires a preflight record and eventually observations. Reopen only an assumption contradicted by those findings.

Approve the research direction and provisional protocol, without treating either as a frozen launch specification. Correct execution is necessary for interpretation; positive headroom is not. Preserve harms, equality and uncertainty. Defer new supervision campaigns, larger collections, extra tasks and scaling until a specific unresolved question warrants them. The earlier paired-critic failure constrains that implementation and regime, not intervention supervision generally.

### 6. Strengthened Research Idea

Ask: **When does a frozen failure-related score support a useful bounded action change under a specified continuation contract?** Separate available local effects, search behavior and score usefulness.

Let x contain restored physical, controller and policy state; h contains only score-visible history. Define q(x,A) as terminal-success probability after chunk A and fixed continuation π under specified future randomness and deadline. Define Q(h,A) by averaging q over hidden states compatible with h under a declared source distribution. Repeated branches from one x estimate q, not Q.

The existing terminal predictor can be tested as a ranking score without asserting causal probability calibration. Useful ranking need not imply calibrated probabilities. If an approximate value has uniform absolute error at most ε throughout the searched region, true gain is at least predicted gain minus 2ε. This is sufficient, not necessary, for useful selection; no such bound is established. Natural AUROC, differentiability, agreement and proximity do not supply it.

### 7. Method Upgrade Plan

Adopt [Round 2 method defaults](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/06-r2-method.md), with the [evidence correction](/Users/yluo/Downloads/Projects/DML/reports/mechanism-study-2026-10-29/07-r2-evidence.md) and Chair qualifications below. All remain provisional.

**Execution:** at a chunk boundary, ingest the observation once, generate nominal A₀ once and fork from the resulting common state/memory. Execute eight commands, subject to common early termination, with the original deadline and at least eight steps initially remaining. Ingest actual observations—and executed actions if required—once at the backend-supported cadence. Discard remaining cached commands and continue from actual history. Verify this schedule and nominal equivalence against the recorded source trajectory before freezing it.

**Action map:** use z∈[−1,1]³ and pⱼ(z)=pⱼ⁰+sin²(πj/9)Dz, j=1,…,8. D contains physical displacement limits determined by preflight. Keep nominal rotations and gripper. The slice uses z=αeₖ, α∈{−1,−½,0,½,1}, with k justified before outcomes. These are absolute commands, not BC-RNN delta actions. The admissible set must include A₀. A proposed bound rejecting nominal is a contract problem to resolve, not grounds to silently drop source states. Reject nonfinite commands and prescribed workspace/command-change violations; do not silently clip.

**Score interface:** preserve the frozen coordinate order, 6D rotation encoding and normalization. Update the scored 8×10 policy slice consistently with execution; retain the two 23D observations, normalized time and past causal inputs for recurrent models. Freeze score direction and deterministic evaluation. A history-only score cannot distinguish these alternatives. Incompatible checkpoints require an explicit interface resolution, not invented training.

**Search:** allocate 16 slots per method: nominal plus 15 proposals. Nonadaptive sampling uses N(0,0.5²I) restricted to admissibility. CEM starts identically with three batches of five; share its first proposal stream with nonadaptive sampling. Update after batches one and two using the distinct batch inputs plus cached incumbent. Two elite units determine weighted mean and diagonal variance; boundary ties share fractional weight. Blend old/elite parameters with weight 0.5, clamp coordinate standard deviations to [0.1,1], and record the weighted-variance convention. Skip updates for all-tied scores or fewer than two distinct inputs.

Cap rejection attempts at 100 per slot, then use cached nominal. Cache exact duplicate model inputs, consume their slots without replenishment, and deduplicate elites. Charge nominal to each allocation even when shared. Retain the nominal-initialized incumbent, replace only on strict score improvement, and resolve other ties by earliest proposal. Nonfinite scores stop the comparison as an interface failure.

### 8. Experiment and Evidence-Chain Plan

Exact replay restores recorded RNG states. Independent repetitions restore the same nonrandom snapshot with separately seeded future policy/environment streams, distinct from optimizer randomness. Pair candidates within repetitions only through verified coupling; matching seed labels alone is insufficient. Discovery and reevaluation streams remain separate. Verify stochastic sources directly: equal observed outcomes do not establish determinism. Do not inject noise merely to create repetitions.

| Proposed phase | Question and allocation | Maximum runs |
|---|---|---:|
| Pilot 0 | Two development snapshots; nominal replay twice each, plus two assigned future streams per snapshot. Check source-trajectory equivalence and stream handling. | 8 |
| Optional Pilot 1 | Four snapshots from distinct development episodes; five slice points × eight discovery streams = 160. Freeze nominal-first discovery choices; reevaluate choice and nominal on eight fresh streams = 64. | 224 |
| Pilot 2 | Eight new development snapshots; freeze nonadaptive/CEM choices, then evaluate nominal and distinct choices on eight paired streams unavailable to search. Allocate 256 total score slots. | 192 |

These are provisional maxima after appropriate deduplication: **424 runs if all phases run**, not 424 unique source episodes, power calculations or automatic allocations. Identical executable branches share outcomes within an evaluation stream; stochastic discovery outcomes never become independent reevaluation. Verified deterministic execution reduces Pilots 1 and 2 to at most 20 and 24 distinct branches.

Record slots, fresh calls, cache hits, invalid draws, exhausted slots, executions, simulated steps and elapsed time separately. Equal slot ceilings need not yield equal fresh scores. Report outcome matrices, ties, paired differences, rescues, harms and score changes. Score differences need not equal success-rate differences. Eight snapshots and eight repetitions cannot reliably resolve small population gains; preserve untouched episodes and streams for later evaluation.

### 9. Paper Narrative and Contribution Rewrite

Proposed framing: “We study when failure-related scores support bounded action changes under fixed continuation. Controlled pilots separate execution validity, conditional action effects and score behavior under search.”

The potential contribution is evidence about the relationship between prediction metrics, optimization behavior and intervention supervision. Existing critic-guided optimization and CEM are background mechanisms; implementing them supplies no novelty claim. H1 need not reveal disagreement, H2 need not favor pairing, and H3 transfer remains later work. Maintain a claim ledger separating completed candidate-selection evidence, review decisions, provisional settings and unimplemented work. A publication narrative should follow the evidence rather than determine which outcomes count as progress.

### 10. Risks, Boundary Conditions, and Alternative Routes

Restricted positions may miss rotation or grasp-timing effects; sparse terminal outcomes may conceal trajectory changes. Small geometric distance does not establish training support. Hidden-state variation, fixed deadlines, frequent rejected proposals and one proposal seed per snapshot limit attribution and generalization.

Execution discrepancies justify repair. Unresolved stochastic comparisons justify considering one documented measurement or specification change, not automatic expansion. Deterministic equality describes tested chunks/snapshots; stochastic ties may reflect insufficient resolution. Local harms remain findings. Interpretable effects permit score comparison without positive gains. Successful selection supports only this contract; CEM-specific mismatch motivates targeted diagnosis. Later alternatives include justified coordinate changes, additional measurements or intervention supervision with explicit resource accounting. None starts automatically, and dense diagnostics do not replace terminal success without redefining the objective.

### 11. Next-Step Execution Checklist

1. Produce the preflight record: controller semantics, nominal admissibility, correction/score consistency, memory/cache cadence, termination and randomness contract.
2. Resolve unsupported choices, including physical limits and weighted variance; version the complete protocol before outcome inspection.
3. Record development episode selection, optional-probe rationale, budgets, interpretation rules and untouched evaluation reserves.
4. Review correctness before authorizing interpretation; after any pilot, record evidence, uncertainty and one bounded next decision. Launch no extra experiments automatically.

The immediate practical task is the code/controller preflight and written contract. This synthesis launches no experiments.
