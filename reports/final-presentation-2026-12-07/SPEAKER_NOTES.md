# Final presentation speaker notes

Core: slides 1–11, 11 minutes 45 seconds. Slides 12–18 are backups for questions. The same notes are embedded in the PowerPoint.

## Slide 1: When does learned evaluation help refine a policy?

Rehearsal: 0:25; cumulative 0:25. Open with the question: a learned policy supplies a good starting motion, but can an evaluator identify a better nearby motion? We started from failure prediction and moved toward measuring the consequences of an actual action choice.

The policy remains central: it provides the nominal motion and resumes after the intervention. The contribution is a verified paired-action testbed, a useful restricted case, and a fresh test of a proposed remedy. Do not promise a universally better controller.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## Slide 2: Predicting failure is different from choosing actions

Rehearsal: 0:55; cumulative 1:20. A history-only alarm can separate risky situations while assigning every candidate in a particular situation the same score. Action-conditioned features allow candidate differences, but the evaluator must still order their consequences correctly.

AUROC remains a valid natural-rollout discrimination metric; it does not by itself establish action-selection utility. The project therefore executes selected actions and follows the frozen policy to terminal success. If asked about RND, logpZO or the early seven-score experiments, treat them as background to this distinction rather than the main benchmark.

Sources:

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#seven-score-fresh-replication-verified--november-3-2026

## Slide 3: Compare motions from the same saved robot state

Rehearsal: 1:15; cumulative 2:35. Explain the flow: roll out the original policy, save the decision state, branch into the candidate motions, then resume the same frozen policy. In evaluation we execute all distinct candidates; at deployment a selector executes only its chosen branch. Match randomness within each study, average futures within each source, then average sources.

Can uses Panda and a diffusion policy for the representation and motion-profile case study. Square-Narrow uses Panda and the released Mulligan controller for actor proposals and structured refinement. They are separate settings, not a pooled leaderboard or a controlled cross-task comparison.

Sources are the independent sampling units: four, eight or sixteen futures do not create that many independent episodes. A privileged opposite-half reference selects using one half of the outcome labels and evaluates on the other, then swaps. It is unavailable at deployment, is not a true oracle, and is not a guaranteed upper bound. Allocated early successes and nominal fallbacks remain in the utility denominators.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md

## Slide 4: The advantage shrank on held-out motion shapes

Rehearsal: 1:30; cumulative 4:05. Start with the positive case: on familiar pulses, object-centered selection reaches 75.59% versus 69.14% for the absolute-coordinate selector and 66.41% nominal. On held-out S-bends, centered is 63.67%, absolute 65.43%, and nominal remains 66.41%. These are Can action templates, not the later GTDynamics bends.

The primary replication contrast is the change in centered-minus-absolute advantage: −8.20 pp, 95% paired source interval [−14.26, −2.34]. Familiar advantage is +6.45 pp [2.54, 10.74]; held-out advantage is −1.76 pp [−6.05, 2.34]. Familiar centered-minus-nominal is +9.18 pp [3.13, 15.23]. This supports a reduced representation advantage, not proof of no possible benefit on held-out motions.

Candidate opportunity also changed: split-future outcome-informed gains over nominal are +8.33 pp on familiar motions and +3.52 pp on held-out bends. The comparison does not isolate representation failure from bank opportunity. This is motion-family transfer within Can, not task transfer. Frozen models share a selection recipe, but selected training iterations differ.

Q&A: all 128 sources and 4,608 main rollouts were retained. The earlier 64-source study remains separate. Integration independently reproduced committed episode statistics; external raw trajectories and model execution were not independently recertified during this presentation review.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## Slide 5: Most actor banks show no observed choice leverage

Rehearsal: 1:25; cumulative 5:30. Lead with composition rather than the method leaderboard. Evaluating the entire actor bank reveals that every candidate and future succeeded in 89 states and failed in 12. The other 27 states have different candidate-average outcomes. This limits the observed average leverage of replacing one candidate in this sampled bank.

Selector success is native 80.86%, Foresight reconstruction 80.47%, FIERCE-inspired 79.39%, and privileged opposite-half 81.74%. Privileged-minus-native is +0.88 pp [−0.20, 2.20]. The visual selectors did not establish improvement over native; the FIERCE-inspired adaptation underperformed it here, but that is not a claim about the published FIERCE system.

Among informative states, learned concordance is native 55.2%, Foresight 54.7%, FIERCE-inspired 46.9%; all corresponding intervals include 50%. Separate outcome halves order one another at about 62–64%, suggesting partly repeatable action signal. The halves use 23 or 25 informative sources, compared with 27 for learned scores.

This is a full-bank expansion of the same previously inspected cohort, not fresh confirmation. Finite-bank invariance does not prove zero true action effects or that no better motion exists. The findings motivate investigating both candidate opportunity and scoring; they do not isolate one causal mechanism.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## Slide 6: Refine the endpoint or bend the policy’s path

Rehearsal: 1:15; cumulative 6:45. This is the ML-plus-optimization construction. The frozen policy supplies six commands at step 60. An endpoint shift moves the short path’s endpoint; a bend moves its middle and returns toward the nominal planned endpoint. GTDynamics produces a joint-motion reference from kinematics, limits and smoothness, then a separately verified bridge converts it to the original controller interface.

The bank has nominal, neutral replan, eight endpoint variants and eight bends. Each family uses ±x/±y probes at 2.5 or 5 mm requested RMS displacement. Only translation changes; rotation, gripper bytes, timing and continuation remain fixed. Rejected constructions retain nominal fallback slots. Neutral and nominal are exact executable duplicates in the recorded banks.

The path pictures are schematics, not measured trajectories. Planned motion and controller execution are distinct. This is fixed-bank selection, not learned-score-driven adaptive optimization; kinematic construction does not establish general contact or collision feasibility. Different actor-bank and refinement cohorts prevent a controlled claim that one generator is superior.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/README.md
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md

## Slide 7: Learn whether a change improves on nominal

Rehearsal: 0:55; cumulative 7:40. The first structured pilot found useful alternatives without establishing consistent learned selection. We then fit a small ridge head to paired terminal-success differences between a candidate and nominal, using the frozen world model’s predicted features averaged over the six candidate steps.

The absolute control uses the same feature map, source data, scaling and candidate bank, with an intercept and an absolute-success target. The relative head has no intercept and nominal is exactly zero. This refits weights under a different paired objective; simply subtracting a nominal constant from an unchanged score would not change the ranking.

All 40 previously inspected sources became development data. Source-held-out folds select regularization, and 64 new sources supply the test. The development signal barely improved on zero prediction. This controlled follow-up tests the whole relative formulation, not label centering isolated from every other regression consequence.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/README.md

## Slide 8: The fresh relative scorer established no gain

Rehearsal: 1:20; cumulative 9:00. The relative head changes the executable action in 53 of 64 sources. It rescues some nominal failures but loses more nominal successes. Success is 84.57%, compared with 85.74% nominal and 84.18% matched absolute. This is the first fresh test of the new relative head.

The primary relative-minus-nominal difference is −1.17 pp [−6.45, +3.52]; relative-minus-absolute is +0.39 pp [−4.69, +5.47]. The result establishes neither a useful gain, equivalence, nor reliable harm. Fourteen rescues and twenty losses count paired outcomes among 512 source–future positions, not 34 independent source changes. Source means improve in six, worsen in five and tie in 53.

Relative concordance is 49.4% [41.2, 57.6] over 24 variable banks. The privileged opposite-half selector reaches 88.09%, +2.34 pp [0, 5.47] over nominal; it uses unavailable outcome labels. The result is conditional on these features, this training set and these motions, and does not invalidate the separate positive Can result.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## Slide 9: More candidates did not establish a learned gain

Rehearsal: 0:55; cumulative 9:55. Average over all 24 balanced expansion orders, preserving nominal and neutral throughout. The x-axis measures available logical slots from this fixed bank, not adaptive optimizer iterations. At K=2, nominal and neutral are identical, so there is only one distinct executable motion.

From six to eighteen slots, native, Foresight reconstruction and FIERCE-inspired change by −0.54, −1.07 and −0.44 pp; all paired intervals include zero. The privileged reference rises by +0.63 pp [0, 1.71], which also does not establish a reliable gain. These curves do not include the new relative head.

The orders and eight futures remain nested within the same 64 sources; this is not additional independent validation. The old32 curve had a larger descriptive privileged increase and remains separate in backup. More options help only when useful alternatives can be recognized: that is the motivating interpretation, not a universal law established by this curve.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/protocol.json

## Slide 10: Opportunity and reliable ordering both matter

Rehearsal: 1:00; cumulative 10:55. Connect each statement to its exhibit. Can supplies a positive result and a replicated reduction in representation advantage on new motion shapes. Square’s native full bank exposes both many invariant banks and weak learned ordering on the variable states. Fresh64 tests the proposed relative objective and candidate availability without establishing a new benefit.

These studies answer related questions, but do not form a factorial experiment. Candidate support, representation, training coverage, target choice, finite labels and continuation recovery can all contribute. The measurements distinguish observed opportunity from ordering diagnostics without uniquely attributing every limitation.

The practical lesson is to evaluate the scorer on the motions the generator actually creates and against the policy’s own nominal action. Beating uniform selection alone would not establish a useful policy improvement.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md

## Slide 11: Evaluate the generator and evaluator together

Rehearsal: 0:50; cumulative 11:45. Close with the contribution: a controlled paired-action testbed, a useful restricted-family case with a transfer limit, and an honest fresh evaluation of a proposed remedy. The central question is whether a frozen evaluator can turn available alternatives into better executed behavior.

One next controlled question is whether matched training on both motion families improves fresh-state ordering on the previously held-out family while the motion bank stays fixed. Training on that family means it is no longer held out in the motion-family sense; evaluation sources must still be fresh.

This is a future study, not a completed result or a new experiment launched for the presentation. Learned factors, adaptive score-guided search and richer dynamics planning remain longer-term directions. End here for the approximately twelve-minute talk; use backup only for questions.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## Slide 12: The earlier apparent gain needs context

Q&A rehearsal: allow 1:15 if asked; outside the 11:45 core. The old32 result did not prove a learned benefit: Foresight-minus-nominal was +1.56 pp [−3.52, +7.81], and its primary comparison against uniform was +2.13 pp [−1.82, +6.73]. The 78.91% result used privileged labels; it was never a deployable method.

Opposite-half gains over nominal are +9.77 pp [0.78, 20.31] on old32 and +2.34 pp [0, 5.47] on fresh64. The nominal rates differ, but this does not prove a randomized change in difficulty or a generator effect. The cohorts remain separate, and the inspected old32 plus eight development states were used only as development data for the new heads.

For candidate size, the privileged six-to-eighteen change is +5.08 pp [−0.20, 11.72] on old32 and +0.63 pp [0, 1.71] on fresh64. Neither interval excludes zero. Preserve the smaller fresh result rather than substituting the more favorable pilot trend.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md

## Slide 13: What the baseline names mean here

Q&A rehearsal: allow 1:00 if asked; outside the core. Mulligan is the released actor/critic controller: take each candidate’s minimum across critic members, then choose the highest value. It is a value-based selection reference, not a calibrated probability of failure.

Foresight reconstruction combines frozen visual encoding, an action-conditioned future-feature predictor and a causal failure readout, with declared reconstruction choices and a candidate-ranking transfer rule. FIERCE-inspired is our visual risk/progress adaptation with shared trainable features and privileged progress supervision during training.

The FIERCE-inspired arm does not reproduce an unavailable Cosmos/Robometer evaluator or the paper’s complete policy-training pipeline. These common-task comparisons do not isolate the causal effect of an entire paradigm. Use the reconstruction and inspired labels whenever the numbers are shown.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## Slide 14: Timing and data allocation: two focused controls

Q&A rehearsal: allow 1:20 if asked; outside the core. The timing study evaluates native plus fifteen actor alternatives with eight paired futures at steps 36 and 60. Across its three disjoint cohorts, the reported combined 128-pair earlier-minus-later gain is −0.39 pp [−1.76, +0.88]. This authorized within-study aggregate is separate from every main-talk cohort.

The timing contrast concerns these two times and this actor bank, not all possible intervention timing or the GTDynamics bank. A shared terminal deadline also changes task phase and remaining recovery time. The outcome-informed rule is privileged.

H2 matches the 24,000-transition cap, MLP/BCE recipe and model initialization seeds while changing acquisition allocation. Three training actions per state minus one is −3.125 pp [−9.375, +3.125] on 64 fresh Can sources. It trades state breadth for branch depth and does not test the new paired relative target. Both intervals permit benefit or harm; neither establishes equivalence.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/intervention-timing-2026-12-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/h2-matched-budget-2026-12-06/README.md

## Slide 15: No established advantage from adaptive search

Q&A rehearsal: allow 1:10 if asked; outside the core. This separate Can experiment optimizes one world-x correction amplitude for an eight-command chunk, bounded within ±1 cm. The same frozen object-centered scorer evaluates Grid-5, evenly spaced Uniform-37, and CEM-37 with five anchors plus thirty-two adaptive proposals. Choices are locked before simulation outcomes; no outcome feedback guides search.

CEM-minus-Grid-5, the primary comparison, is +2.34 pp [−1.17, +6.64]. CEM-minus-Uniform-37 is +0.20 pp [−1.95, +2.15]. All three selectors improve on nominal in their paired comparisons, but those gains cannot be attributed specifically to adaptivity.

This is one correction parameter, one frozen model and one prescribed optimizer random stream, not full-dimensional motion optimization. Only final selected actions were simulated. It does not establish success at intermediate search budgets, transfer, or resistance to score exploitation; keep it separate from the fixed GTDynamics bank.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/RESULTS.md

## Slide 16: Fresh64: all selectors and motion families

Q&A rehearsal: allow 1:15 if asked; outside the core. All columns reuse the same 64 sources and eight paired futures. Union has eighteen logical slots; each family restriction has ten, including nominal and neutral. Neutral is executable-identical to nominal. Uniform is an expected mixture over logical slots, preserving multiplicity, not a separately realized binary arm.

Asterisks mark unavailable outcome-label diagnostics. Opposite-half chooses with four futures and evaluates on four, then swaps; same-bank hindsight chooses and evaluates using the same eight labels and is optimistic. Neither is a true oracle or an upper bound on all possible search headroom.

The frozen union primary remains relative-minus-nominal −1.17 pp [−6.45, +3.52]. Endpoint relative-minus-absolute is +5.86 pp [0.20, 12.11], but it is a secondary, unadjusted family comparison; it cannot replace the union result. No family winner or threshold was selected after fresh outcomes.

Q&A detail: union relative-minus-native is +1.17 pp [−3.32, 6.05], relative-minus-Foresight +2.93 pp [−3.13, 9.18], and relative-minus-FIERCE-inspired +0.78 pp [−4.10, 5.66]. These do not establish superiority. Native path-bend-minus-union is +0.78 pp [−3.91, 5.27], while path-bend-minus-nominal is −1.56 pp [−6.05, 1.95].

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/results.json

## Slide 17: What the evaluation and verification establish

Q&A rehearsal: allow 1:20 if asked; outside the core. Average future outcomes within each source, then average sources. Resample complete sources for uncertainty, preserving matched futures. Rescue/loss counts refer to source–future outcomes; informative-state concordance does not turn candidate pairs into independent samples. Intervals condition on frozen models, banks and recorded future panels; secondary intervals are unadjusted.

Opposite-half selection uses different labels for choice and evaluation, reducing same-bank selection bias but remaining noisy and unavailable at deployment. Same-bank hindsight is optimistic. Neither procedure proves an oracle upper bound. Deduplication evaluates identical executable commands once while retaining logical-slot multiplicity in uniform expectations; fallbacks and allocated sources remain included.

Fresh64 passed the unchanged standalone Linux audit, and all 3,285 downloaded raw files matched the passed inventory. An independent local calculation reproduced method means, paired contrasts and ordering diagnostics. The original whole-run hash failure was preserved; audit-only recovery moved logs outside the checked raw tree and collected no new scientific trials.

The integration independently reproduced H3 episode arithmetic but did not independently recertify external raw trajectories or model execution. File locks and timestamps support recorded causal ordering, not tamper-proof attestation. Verification validates the declared procedures and records; it does not expand the scientific claim beyond the tested settings.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json
- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md

## Slide 18: Next experiments should isolate one mechanism

Q&A rehearsal: allow 1:00 if asked; outside the core. The immediate transfer question is whether matched training on both families improves ordering on fresh states from the previously held-out family. Keep bank, evaluation, fit-selection budget and continuation fixed so the training-support question is interpretable.

A separate candidate-opportunity study can hold the scorer and source states fixed while varying construction or timing. Adaptive score-guided search should face equal-cost nonadaptive coverage, with choices locked before outcome collection. The existing scalar Can study motivates that control but does not settle a richer search space.

Nominal-protection rules, learned factors and richer contact-aware planning are proposals requiring development data and new frozen fresh tests. They were not tuned or launched on the presentation cohorts. Preserve the current negative and inconclusive findings rather than retrospectively selecting favorable banks, families or thresholds.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/INTERPRETATION.md
