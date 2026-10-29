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
