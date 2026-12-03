# Contribution decision: learning action effects that generalize

November 1, 2026. Decision and proposed protocol only; no new experiment, training run, or goal was launched. This document interprets the completed studies without changing their endpoints or results.

**Current planning follow-through:** [comparative mechanism study plan](MECHANISM_PLAN.md). It prioritizes reference-method evaluation and explanatory tests, while preserving our custom score as a secondary comparison. The earlier six-cell design below is an optional instrument, not the default next run.

## Scope clarification from the subsequent discussion

The user clarified that the preferred overarching contribution is **benchmarking relevant existing approaches and explaining the mechanisms behind their differences**. Finding missing combinations of design choices can help, but is not the organizing principle. Removing or adding components is one way of testing an explanation, not the definition of mechanistic research. This is closer to the original proposal's explicit evaluation-study objective. Developing a new method that beats existing systems is not a prerequisite.

This clarification broadens the recommendation below. The supervision-by-conditioning factorial remains a useful candidate sub-study; it should not become the project's entire identity or be launched automatically before mapping the closest reference methods. Its proposed fresh-test endpoint remains provisional until that protocol is explicitly approved and frozen. No completed experiment or endpoint changes.

The umbrella question is: **which design choices make failure-related information useful for intervention, and under which evaluation conditions do their benefits hold?** The possible contribution is a controlled answer, including interactions or limitations that whole-method comparisons do not isolate. An untested combination alone is not a scientific contribution; each added cell must distinguish plausible explanations or test a consequential generalization claim.

### Two complementary comparisons

1. **Reference-method evaluation.** Select a small number of relevant, feasible published approaches. Verify available implementations against their documented behavior in supported settings, then record every change needed for a common evaluation interface. Preserve their essential training targets, inputs, and use of the score. Do not equalize architectures by silently removing a method's defining component, or call a loss-only adaptation a full reproduction.
2. **Mechanistic investigation.** Establish a reproducible behavior, formulate competing explanations, derive predictions that distinguish them, and choose the appropriate evidence. This may involve conditional analysis, score/outcome response curves, training dynamics, controlled interventions, analytical reasoning, or matched component experiments. An ablation identifies dependence on a component under its intervention; by itself it need not explain how that dependence arises or which consequence of removal matters.

A complete policy-training system and a fixed-policy runtime score do not share the same endpoint automatically. Compare compatible scoring components under the fixed-continuation protocol, labeling adaptations, and keep full policy-improvement results separate if later reproduced. Similarly, evaluate action-independent monitors at alarm decisions with a specified response; their inability to rank pending actions is not a failure of their original intended function.

### Coverage today

| Layer | Existing evidence | What remains |
|---|---|---|
| Evaluation infrastructure | Audited state restoration, matched continuations, executable correction families, source-level intervals, and frozen test choices | Broader tasks/policies and a stable comparison specification |
| Literature-based scoring components | Released FAIL-Detect RND/logpZO networks adapted to local inputs; numerically checked Diff-DAgger loss adaptation | Fidelity records and compatible reference implementations for the closest learned approaches |
| Matched controls | Predictive versus temporal supervision; branch BCE versus paired effect loss; representation and fitting controls; grid/uniform/CEM search | A literature-linked matrix distinguishing tested, untested, incompatible, and confounded combinations |
| Generality | Fresh-source checks within Panda Can and the current policy/correction setting | Training-dataset replication and targeted transfer tests |

The natural-detector report explicitly states that Foresight and FIERCE were conceptual references rather than reproduced systems. As checked on November 1, the [linked FIERCE repository](https://github.com/ar-mine/FIERCE) still contains only a preparation README. A paper-based implementation is possible but must be identified as such and audited; it is not an available official code baseline. This is an implementation-feasibility constraint, not evidence against the paper.

### Next planning deliverable

Before additional training, make a **mechanism-and-evidence map**, supported by a paper-to-design-choice inventory. For each robust reported or observed difference, record competing explanations, their distinct predictions, available evidence, the smallest discriminating analysis/intervention, and a condition under which the explanation should fail. The supporting paper inventory records score inputs, data/labels, objectives, representation, behavioral use, endpoints, implementation fidelity, and existing controls. An empty design-space cell is not itself a reason to run an experiment.

Illustrative hypotheses, not established explanations:

| Candidate explanation | Distinguishing prediction | Suitable evidence beyond adding/removing modules |
|---|---|---|
| A score mostly recognizes between-state difficulty rather than within-state action effects | Strong aggregate discrimination can coexist with weak ordering of alternative actions at the same state | Analyze between-state versus within-state score/outcome variation and conditional ranking on matched branches. Centering scores is diagnostic and does not change their within-state ranking. |
| Coordinate-dependent learning dynamics drive the representation difference | Function-equivalent initial models diverge during fitting in ways related to input scaling/correlation and action-sensitive updates | Track predictions and gradients in a common executable-action coordinate system, then test a specified conditioning/optimizer intervention. Correlated gradient statistics alone do not establish the explanation. |
| More search increasingly exploits score errors | Predicted improvement grows with search while independently measured utility stalls or falls; error concentrates around selected actions | Compare predicted and measured local response curves and selection error across fixed budgets, separating lack of executable headroom, score error, and failure to maximize the score. Use independent continuation estimates for outcome-based selection diagnostics. |

The existing five-action/eight-future banks permit coarse response and noise analyses. The continuous pilot's 1,001-point sweep contains predictions, not 1,001 measured action outcomes. A dense empirical response surface would require separately authorized collection. Finite-future uncertainty and privileged snapshot information must remain explicit.

The test of an explanation is whether it correctly anticipates behavior under a new condition or targeted intervention, including when the effect should disappear or reverse. The proposed six-cell factorial is one possible instrument if it discriminates the chosen hypotheses; it is not the default next execution. A benchmark difference or a module's ablation effect alone is not a complete mechanism.

For example, a predictive-supervision comparison must hold temporal context constant; a ranking-loss comparison must hold branch data constant; a geometry comparison needs an information-preserving conditioning control; and an adaptive-search comparison needs an equal-query nonadaptive control. We already have parts of this program. These examples are experiment rationales, not a claim that all corresponding combinations are absent from the literature.

A common evaluation should retain three distinct outcomes: natural failure prediction, within-state action-effect/ranking accuracy where the method accepts actions, and actual intervention utility under a specified rule. Differences in data access, model capacity, and inference cost belong in the report. Selected matched controls can isolate their effects; a method leaderboard alone cannot.

## Decision

**Within the comparative program above, study when intervention supervision produces useful action effects at unseen robot states.** A promising component question is supervision versus input conditioning. Its priority should follow the reference-method and design-choice map. A new detector, paired loss, relative coordinate system, or CEM implementation is not required as the contribution.

Working title: **When Does Counterfactual Supervision Improve Robot Actions?**

The intended contribution, conditional on future evidence, is:

> Identify which combination of intervention supervision and representation learns action effects that transfer to new states and corrections, explain failures using matched controls, and validate the resulting training recommendation through execution.

This is a research commitment, not a finding already demonstrated. The most useful hypothesis to test first is that the value of paired supervision depends on how the action effect is represented and conditioned. An equally legitimate finding would be that ordinary outcome supervision with suitable conditioning suffices. We must not require the paired loss to win.

The existing positive result is narrower: an information-preserving coordinate change improved a particular score's fresh action choices. The current experiment set does not identify the contribution of paired supervision within that representation, nor establish a distinct geometric principle. We should resolve those two points before scaling.

## 1. Explanation: what the project actually studies

Freeze a continuation policy, an episode deadline, and an executable correction family. At a decision point, apply one corrected chunk and then resume the same policy. Let `Q(h,z)` denote success probability conditional on score-visible history `h` and correction parameter `z`; `z=0` is the nominal chunk. The quantity needed for deciding whether to change the action is the nominal-relative effect `Q(h,z)-Q(h,0)`.

Repeated simulator branches estimate effects at the fully restored snapshot, which can contain information hidden from `h`. They are noisy observations of that snapshot's outcomes, not exact labels for every history-equivalent state. Eight continuations are nested within one source; they do not produce eight independent initial states.

This makes the project a restricted action-value learning and policy-improvement study. The base policy's original training method is not needed to define the problem. The tested instances nevertheless remain specific to their policies. An already optimal policy under the same information and objective leaves no expected correction benefit.

The coherent intervention mechanism is now established: bounded corrections to a chunk through a fixed smooth envelope, with a stated objective, search distribution, budget, and nominal fallback. The earlier mixture of unrelated candidate types remains a historical demo. The new generator does not require sampling alternative actions from the base policy.

### Evidence already available

| Completed comparison | Verified result | What it supports—and leaves open |
|---|---|---|
| Auxiliary future prediction versus matched temporal failure model | AUROC difference +0.0056, paired 95% interval [−0.0145, +0.0246] | No established auxiliary-prediction benefit in that detector experiment. |
| Paired-effect loss versus ordinary BCE on identical branch data | Identical choices on all 64 fresh sources | The original representation/training setup did not turn the extra objective into better choices. This is not population equivalence or a verdict on every paired objective. |
| Relative action inputs and longer fitting | Much better training fit; no corresponding development improvement | Expressing or fitting the training effects is insufficient for generalization. |
| Label reliability and coverage diagnostics | Opposite-half simulator selection improved over nominal; substantial pair ties and finite-future noise remained | There is usable effect signal, but noise, hidden information, and cross-state transfer must be separated. More repeated futures is not an established cure. |
| Object-centered versus absolute inputs, common development selection | +5.76 percentage points [1.27, 10.25], 128 fresh sources | Representation/conditioning matters in this Can setting; both arms used paired training. There is no geometry+BCE control yet. |
| Continuous CEM-37 versus Grid-5 | +2.34 points [−1.17, 6.64], 64 fresh sources | Additional utility from the finer adaptive search is unresolved. |
| CEM-37 versus equal-budget Uniform-37 | +0.20 points [−1.95, 2.15] | No established adaptive-search advantage. Both can improve over nominal here. |

These are separate cohorts and comparisons, not a pooled sequence of increasingly successful methods. Intervals are those of the original protocols and are conditional on their fitted models. They do not capture uncertainty from collecting a new training dataset.

Evidence: [natural detector results](../presentation-detector-2026-10-29/RESULTS.md), [paired supervision](../paired-supervision-2026-10-29/RESULTS.md), [action representation](../action-representation-2026-10-30/RESULTS.md), [fixed-budget fitting](../action-fixed-budget-2026-10-31/RESULTS.md), [label/coverage study](../label-coverage-2026-10-31/RESULTS.md), [geometry development](../geometry-aware-2026-11-01/RESULTS.md), [fresh geometry evaluation](../geometry-fresh-2026-11-01/RESULTS.md), [continuous pilot interpretation](../continuous-geometry-2026-11-01/INTERPRETATION.md).

### What changes in the proposal

- **H1, prediction versus decision utility:** retain as motivation and evaluation discipline. It is not our leading originality claim.
- **H2, intervention supervision:** make this central, with a matched ordinary action-value learner as the essential baseline. Separate the benefit of collecting branch outcomes from the benefit of adding a paired loss.
- **H3, transfer:** make unseen states and correction regions the test of whether an H2 conclusion is useful. Off-grid interpolation, a new correction direction, a different task, and a different policy are different transfer claims.

This preserves the proposal's intended evaluation contribution while narrowing the experimental question. See the [original proposal](../../paper/Proposal%20Template/project_proposal_final.tex).

## 2. Critical review: overlap and unresolved confounds

### Closest literature and the consequence for our claim

The review used primary texts available on November 1, 2026, including the cited versions of recent preprints. This is a targeted contribution check, not proof that no other related work exists.

| Primary source | Relevant overlap | Consequence |
|---|---|---|
| [QT-Opt](https://arxiv.org/abs/1806.10293), §4.2 | Uses CEM to maximize a learned action value. | Critic-guided continuous search is established. Our fixed continuation and one intervention define the experiment, not a new optimizer. |
| [FIERCE](https://arxiv.org/html/2609.18651v1), §III-C and §IV-D | Same-state branches, repeated continuations, and an action-ranking loss; its no-ranking ablation retains branch data. | “Add paired supervision” is already covered. A different loss formula alone is weak novelty. |
| [AD-WM](https://arxiv.org/html/2609.30264v2), §III-E | Separates factual prediction error, action ranking, and optimizer-relevant elite regret. | Prediction-versus-control disagreement and search-aligned diagnostics are established concerns. |
| [RESCUE](https://arxiv.org/html/2610.13516v1), especially its intervention framework and limitations | Evaluates robot runtime monitors through restored-state Continue/Recover counterfactuals and intervention value. | This is especially close to original H1. Learning effects for a structured correction family is a distinction, but not sufficient novelty by itself. |
| [Mulligan](https://arxiv.org/html/2610.05882v1), §J.1–J.6 | Studies robot critic reranking, data composition behind frozen actors, objectives, ensembles, and proposal counts. | Generic “critic ablations” or “more diverse data helps” is too broad. Our controlled effect-generalization claim must be more specific. |
| [Gabillon, Lazaric, and Ghavamzadeh: Rollout Allocation Strategies for Classification-based Policy Iteration](https://mohammadghavamzadeh.github.io/PUBLICATIONS/icml10-rollout.pdf) | Allocates rollout budgets across states and actions to support policy improvement. | Allocation of simulation effort is not a new question. It is a possible later empirical factor, not our sole novelty claim. |
| [SO(2)-Equivariant Reinforcement Learning](https://arxiv.org/abs/2203.04439) | Uses geometric structure in action values and policies. | Geometry is established. Our present coordinate change is not an equivariant model and provides no symmetry guarantee. |

The new close references strengthen the case for a focused empirical contribution. They weaken claims based only on combining familiar ingredients. Direct numerical comparisons to these papers would be invalid with different tasks, policies, data, and resources; a small adaptation must be labeled as such rather than called a reproduction.

### Concerns that would defeat a proposed claim

| Concern | Evidence or missing evidence | Consequence and remedy |
|---|---|---|
| Paired supervision might be unnecessary | The original P/B comparison was null; geometry experiments used P in both arms. | Fatal to a claim that pairing caused the geometry result. Add geometry+BCE and matched counterparts. |
| The apparent geometry benefit might be generic conditioning | The representation is an invertible linear change retaining the object world anchor, with equal information/capacity and matched initial functions. | Fatal to a new geometric-expressivity claim. Add a label-free conditioning control; describe any benefit as parameterization-dependent unless stronger evidence appears. |
| Better fit may not imply better effects at new states | Earlier representation pilots dramatically improved fit without improving development execution. | Use fresh execution and action-effect errors; training loss is only a diagnostic. |
| Privileged simulator gains may overstate learnable gains | Full snapshots contain more than the score input, and eight-future differences remain noisy. | Treat simulator selectors as diagnostics, not achievable learner guarantees. Preserve source-level uncertainty. |
| The desired finding may already be a known critic-training effect | The closest papers cover substantial parts of the motivation and mechanism. | Require a reproducible interaction or actionable regime-dependent conclusion beyond one ablation table. More computation alone cannot resolve this concern. |

### The interpretation of geometry needs particular care

The current head subtracts object position from gripper/nominal-plan positions and retains the object anchor. It does not add information or impose rotational equivariance. Coordinate transforms change optimization, regularization, and finite-budget estimation even when the represented function class is unchanged. That is scientifically interesting, but it is a different claim from encoding a new physical invariance.

A whitening control can test whether a standard numerical conditioning treatment explains the result. It cannot exhaust every possible preconditioner. If object-centered inputs outperform that one control, we can claim benefit beyond the tested control—not a universal proof of geometric specificity. In addition, task symmetry alone does not make fixed-continuation action values invariant: the continuation policy, horizon, and robot workspace also matter.

### What we can honestly claim now

We have an audited mechanism pipeline, useful bounded corrections in one setting, several informative negative results, and a fresh positive coordinate-parameterization result. That is sufficient for a substantive class project. We do not yet have an established new method, a general paired-supervision advantage, a transfer result, or a defensible adaptive-search improvement. A conference paper remains contingent on stronger evidence and a more complete related-work assessment.

## 3. Improvement plan: the smallest decisive next study

### Stage A — resolve supervision versus conditioning on existing data

**Purpose:** determine whether the promising geometry result is attributable to paired supervision, coordinate conditioning, or an interaction between them. This is an exploratory development study because earlier development outcomes motivated it. Do not evaluate new variants on previously inspected test cohorts.

Proposed factorial, six cells:

| Inputs | Ordinary branch-outcome BCE | Same BCE plus measured nominal-relative effect loss |
|---|---|---|
| Absolute coordinates | A–B | A–P |
| Whitened absolute coordinates | W–B | W–P |
| Object-centered coordinates | G–B | G–P |

Controls and fixed choices:

1. Reuse the 128 training sources 28000–28127 and 32 development sources 28200–28231, with the same complete five-by-eight outcome banks. Do not add independent labels to only one cell.
2. Retain the current frozen history context and identical direct input information in all cells. All heads have 11,841 parameters. Use three matched initial functions/seeds, the same optimizer, batch exposure, 2,000-update ceiling, and existing nine checkpoint times. Keep all members; no best-member selection.
3. Fit an invertible whitening transform to the direct geometric/action input block using training inputs only, without outcomes. Leave the frozen history embedding unchanged. Specify the positive covariance regularizer, centering, scaling, and first-layer/bias mapping before training; do not truncate dimensions. Verify equality of initial predictions. This transform specification and its handling of weight decay are execution-check requirements, not options to tune on development utility.
4. Keep BCE and paired-loss definitions/weight consistent with the earlier matched experiment. Record gradient scale and training fit as diagnostics. Do not perform an unreported weight sweep when an arm disappoints. A null result concerns this objective and weight, not every form of paired supervision.
5. Select each cell's ensemble checkpoint by the same minimum development nominal-relative action-effect MSE rule, with earlier-update exact ties. Report all checkpoint curves as well as selected results. Also report the common final-update comparison so the development-selection effect is visible.
6. Keep execution selection fixed to the same Grid-5 generator for this study. Changing both the critic and search algorithm would confound the result. Use nominal, uniform-choice expectation, the development-selected constant, zero-effect prediction, and the existing split-half simulator diagnostic as controls.

This is 18 small fits. Local CPU execution is appropriate if the execution check confirms a short runtime; the cluster remains the priority for new simulator collection. These fits are not authorized or launched by this contribution decision.

The main quantities are the P-minus-B difference within each representation and the geometry interaction:

`I = (utility(G–P) − utility(G–B)) − (utility(A–P) − utility(A–B))`.

The analogous interaction in action-effect MSE helps interpretation, but development execution and errors are exploratory; no confirmatory significance claim should be based on repeatedly reused development sources. Report W alongside A and G, even if it removes the attractive geometry story.

### Stage B — confirm the comparison prospectively

Freeze all six ensembles under the common rule before any new outcome collection. Use new source IDs after checking the allocation registry. The proposed first confirmation uses 128 fresh sources, all five executable corrections, and eight paired futures per eligible source: at most 5,120 main continuations plus declared engineering checks. Early successes remain in the allocated denominator. Bank collection can evaluate all six selectors at the same simulation cost because the executable action bank is shared.

The confirmatory primary endpoint should be the source-average execution interaction `I` above, frozen before collection. The within-geometry P-minus-B effect is a necessary companion for any positive paired-supervision claim; a positive interaction alone can arise because pairing hurts A. Report all cells, all contrasts designated secondary, rescues/lost successes, action-effect MSE, tie-aware concordance, nominal gain, and the effect of checkpoint selection. Use source-cluster intervals; distinguish evaluation uncertainty for frozen ensembles from training-set uncertainty. Three weight seeds are not three independently collected datasets.

Resource plan: reuse CPU simulation on ICE, provisionally 32 CPUs and a bounded four-hour job. The recent pilots suggest a collection of this size is practical, but re-estimate from a frozen-protocol engineering check before committing a wall-time forecast. No GPU-simulator migration is needed to answer this question. No reduced cohort or changed endpoint if results are slow or unfavorable.

### Stage C — earn a broader contribution only if warranted

One factorial on Can is a mechanism pilot, not the whole paper. A stronger empirical paper needs the conclusion to survive a separately collected training set and a second task or policy regime, with the same mechanism and declared limits.

Two extensions have distinct purposes:

- **Transfer of effects:** first evaluate prespecified unseen amplitudes as interpolation. A stronger H3 test uses a held-out region/direction or temporal parameter of a single coherent correction generator, with a protocol fixed before outcomes. Do not describe interpolation between the five x anchors as task transfer or full action-chunk optimization.
- **Value of supervision per resource:** once the training mechanism is understood, compare broader state coverage, richer within-state correction coverage, and repeated futures under a declared budget. Keep model capacity, fitting, selection data, and evaluation matched. Equal terminal-outcome counts are not automatically equal simulator cost: account for state prefixes, branch lengths, selection data, pretraining, and CPU time. This should test a particular explanation supported by Stages A/B, rather than launch a broad allocation sweep by default.

Paper-level comparators should include ordinary outcome action-value learning, a clearly labeled established paired-ranking objective adaptation, and nonadaptive correction selection. A temporal-difference/IQL comparator becomes necessary if we claim superiority over general offline critic learning; it is not needed to establish the narrower matched BCE-versus-paired-loss mechanism result. Do not claim full FIERCE or Mulligan replication from a loss-only baseline.

### Decisions fixed before seeing new results

| Outcome | Interpretation and next decision |
|---|---|
| G–B matches G–P and both improve over A | The gain is not evidence for the paired objective. Study representation/conditioning only if it replicates; do not rename this as a paired-supervision success. |
| W matches G across objectives | Generic conditioning explains the tested coordinate advantage adequately; abandon a geometry-specific contribution claim. |
| Pairing helps all representations similarly | Useful evidence for that objective, but not the proposed representation interaction. The broader paired-supervision benefit has precedents and is not sufficient originality by itself. |
| Pairing helps after suitable conditioning and the interaction survives fresh execution | Evidence for the proposed training mechanism. Replicate and test transfer before recommending it broadly. |
| Lower effect MSE does not improve execution | Check action margins, ties, and error near selected actions; retain the negative utility result. Do not choose a new endpoint post hoc. |
| Effects disappear with a new training set, task, or policy | Report the dependence and narrow the claim. This is not generalization evidence. |
| No distinct, reproducible conclusion beyond established baselines | Finish a rigorous class-project report. Reconsider the research question rather than extend trials until a favorable comparison appears. |

## Immediate next action

Review and freeze the Stage A encoding/initialization and matching specification before execution. The decision today is to prioritize this six-cell diagnostic over a larger training run, new optimizer, or simulator port. A future authorization should refer to that bounded protocol. Preserve every historical finding and report negative outcomes on equal terms.

## References and record

The five additional close/background references found absent from the local library are listed in [new-references.bib](new-references.bib). FIERCE and AD-WM were already present. Import status and item keys are recorded separately in `zotero-import-receipt.json` after verification. Bibliographic import does not imply PDF attachment or a reproduction of the papers.

Primary working artifact: [research progress](../../RESEARCH_PROGRESS.md). This assessment separates observed evidence, proposed hypotheses, and future experiments; it does not modify the original proposal or the completed experiment protocols.
