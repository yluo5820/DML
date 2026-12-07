# Presentation notes, revised deck

10 main slides, planned for 12 minutes. Slides 11–12 are optional discussion material. The first paragraph for each slide is a speaking cue; remaining entries support preparation and questions.

## 1. Refining a learned policy

Our question is simple: once a learned policy proposes a motion, can another learned model find a better nearby motion? We keep the original policy as the starting point, make a small change, and then let the same policy continue. We began with failure prediction, but the question we ultimately test is whether the evaluator helps the robot choose an action that actually works better.

Timing: 0:30; cumulative 0:30.

Scope: the contribution is a verified paired-action testbed, a useful result in a restricted motion family, and a fresh evaluation of a proposed remedy. These results do not establish a generally better controller.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## 2. An alarm does not tell us which motion is better

Predicting that a rollout will fail and choosing a better action are different jobs. A model may recognize that a situation is risky without telling us which of several motions would help. For example, if it only sees the history, every candidate action at that state receives the same score. Even when we give it the proposed action, we still need to check that its ranking agrees with what happens after execution. That is why our evaluation follows the selected motion all the way to terminal success.

Timing: 1:00; cumulative 1:30.

Q&A — prediction metrics: AUROC is a valid measure of natural-rollout discrimination, but it does not by itself establish within-state action-selection utility. Action-conditioned features make candidate-dependent scoring possible; they do not guarantee useful ordering.

Q&A — background: the earlier RND, logpZO and seven-score studies motivated this distinction. Their prediction results are not substituted for the executed-action evidence shown here.

Sources:

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#seven-score-fresh-replication-verified--november-3-2026

## 3. Test different motions from the same state

We compare motions by starting from the same saved robot state. We execute one candidate, restore the state, and try the next. After each short intervention, the same frozen policy takes over again. We also match the continuation randomness and the deadline, so an action is less likely to win just because it received an easier continuation. We repeat this across different starting states. The important sample size is the number of those states; repeated futures help measure each state, but they are not extra independent episodes.

Timing: 1:15; cumulative 2:45.

Q&A — settings: Can uses a Panda robot and a diffusion policy for the motion-family and representation study. Square-Narrow uses Panda and the released Mulligan controller for actor proposals and structured refinement. They are separate settings, not a pooled leaderboard or a controlled comparison between tasks.

Q&A — statistical protocol: average future outcomes within each source, then give sources equal weight. Resample complete sources for paired uncertainty, retaining the matched candidate and future outcomes. Rescue/loss counts refer to source–future outcomes; conditional concordance does not make candidate pairs independent samples. Intervals condition on frozen models, banks and observed future panels; secondary intervals are unadjusted. For fresh64 specifically, use 64 allocated sources, eight futures each and 10,000 percentile source-bootstrap draws with seed 2026120604.

Q&A — privileged references: opposite-half selection chooses using one half of the outcome labels, evaluates on the other half, then swaps. For the eight-future studies this means four for choice and four for evaluation. H3 uses all six directed two-versus-two splits of four futures. This reduces same-bank selection bias but remains noisy and unavailable at deployment. Same-bank hindsight chooses and evaluates on the same labels and is optimistic. Neither is a true oracle or a guaranteed upper bound on all possible improvement.

Q&A — inclusion and duplicates: retain every allocated source, early successes and nominal fallbacks in utility. Evaluate identical executable commands once, then map them back to logical slots; uniform expectations retain slot multiplicity. Models and candidate choices are frozen before scientific outcome evaluation. Recorded commands, causal inputs, source/model identities and replay/order checks support the declared comparison.

Q&A — verification boundary: fresh64 passed the unchanged standalone Linux audit, and all 3,285 downloaded raw files matched its passed inventory. Independent local calculations reproduced method means, paired contrasts and ordering diagnostics. The original whole-run hash failure remains preserved; audit-only recovery moved logs outside the checked raw tree and collected no new scientific trials. H3 episode arithmetic was independently reproduced, but its external raw trajectories and model execution were not independently recertified during integration. File locks and timestamps support recorded causal ordering; they are not tamper-proof attestation.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json

## 4. A gain on familiar motions shrank on new shapes

The Can study gives us a useful positive case and a clear limit. On the familiar pulse motions, the object-centered model selected actions that succeeded about 76 percent of the time, compared with about 69 percent for the absolute-coordinate model and 66 percent for the unchanged policy. We then kept the models frozen and changed the alternatives to an unfamiliar S-shaped motion. The object-centered advantage disappeared in the point estimates. Across the same 128 fresh states, its advantage over the absolute model fell by 8.20 percentage points. So an evaluator that is useful for one motion family may not remain useful for the motions a different search procedure produces.

Timing: 1:40; cumulative 4:25.

Q&A — exact estimates: familiar pulse success is nominal 66.41%, absolute 69.14% and object-centered 75.59%; held-out bend success is nominal 66.41%, absolute 65.43% and object-centered 63.67%. Centered-minus-absolute is +6.45 pp [2.54, 10.74] on familiar motions and −1.76 pp [−6.05, 2.34] on held-out motions. The primary paired change is −8.20 pp [−14.26, −2.34]. Familiar centered-minus-nominal is +9.18 pp [3.13, 15.23]. The held-out interval does not prove that benefit is impossible.

Q&A — interpretation: observed candidate opportunity changed too. Split-future outcome-informed gain over nominal is +8.33 pp on familiar pulses and +3.52 pp on bends. The comparison therefore does not isolate representation failure from differences in candidate opportunity. This tests motion-family transfer within Can, not transfer to a new task. Both frozen pipelines share the model-selection recipe but retain different selected training iterations.

Q&A — cohort and provenance: 128 fresh sources, four paired futures per candidate and nine unique candidate commands give 4,608 main rollouts. All sources remain included. The earlier 64-source H3 cohort stays separate. These are Can command templates, not the GTDynamics bends used later. The presentation review independently reproduced committed episode statistics, without recertifying the external raw trajectories or executing the models again.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## 5. Most proposals led to the same observed outcome

Next we asked what the policy’s own candidate bank actually contains. On Square-Narrow we evaluated all 32 proposals at each of 128 saved states, with 16 continuations per candidate. In 89 states, every observed continuation succeeded; in 12, every continuation failed. Only 27 states had different candidate-average outcomes. That leaves limited observed room for choosing a different proposal to improve average success. On those variable states, the learned scores also ranked actions only weakly. We therefore have two things to investigate: whether the bank offers useful alternatives, and whether the evaluator can recognize them.

Timing: 1:30; cumulative 5:55.

Q&A — baseline names and provenance: Mulligan is the released actor and native critic; take each candidate’s minimum value across critic members and choose the highest. It is a value-based reference, not a calibrated failure probability. Foresight reconstruction combines frozen visual encoding, an action-conditioned future-feature predictor and a causal failure readout, with declared reconstruction choices and a candidate-ranking transfer rule. FIERCE-inspired is our visual risk/progress adaptation with shared trainable features and privileged progress labels during training. It does not reproduce the unavailable Cosmos/Robometer evaluator or the complete published policy-training pipeline. Inputs, targets and training histories differ, so the comparison does not isolate the causal effect of a whole paradigm.

Q&A — success rates: native 80.86%, Foresight reconstruction 80.47%, FIERCE-inspired 79.39% and privileged opposite-half selection 81.74%. Privileged-minus-native is +0.88 pp [−0.20, 2.20]. Neither visual selector established an improvement over native; the FIERCE-inspired adaptation underperformed native here, which is not a result about the published FIERCE system.

Q&A — ordering: conditional concordance is native 55.2%, Foresight 54.7% and FIERCE-inspired 46.9%; all corresponding intervals include 50%. Opposite outcome halves order one another at about 62–64%, suggesting partly repeatable action signal. The outcome-half calculations use 23 or 25 informative sources, compared with 27 for learned scores.

Q&A — limits: this is a full-bank expansion of a previously inspected cohort, not an independent fresh replication. Identical observed outcomes in a finite bank do not prove zero true action effects or that no better motion exists. These findings motivate testing both candidate construction and scoring; they do not identify one cause.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## 6. Refine the motion around the policy’s plan

We then built specific alternatives around the policy’s motion. An endpoint shift moves the end of the short path slightly to one side. A path bend moves the middle of the path and brings the planned endpoint back toward nominal. GTDynamics turns these requests into a joint-motion reference using kinematics, limits and smoothness. A separately verified conversion produces commands for the original controller. We score this small fixed bank, execute one motion, and let the same policy continue. The policy stays central; we are only changing its next six commands, or about three tenths of a second.

Timing: 1:30; cumulative 7:25.

Q&A — bank design: Square-Narrow intervenes at step 60 with deadline 400. The bank has 18 logical slots: nominal, neutral replan, eight endpoint variants and eight path bends. Each family uses ±x/±y probes at 2.5 or 5 mm requested RMS translation. Rotation, gripper bytes, timing and continuation remain fixed. Rejected constructions retain their nominal fallback slots. Neutral replan and nominal are executable-identical in the recorded banks.

Q&A — construction limits: the path pictures are schematics, not measured trajectories. Planned reference motion and controller execution are distinct. GTDynamics supplies a kinematic reference and the bridge uses a robot/static-scene model; this does not establish general contact or collision feasibility, a global optimum, or superiority over simpler generators.

Q&A — scope: this is a fixed bank followed by scoring, not adaptive optimization driven by the learned score. The actor-bank and structured-refinement studies use different cohorts, so their success rates do not isolate an effect of changing the generator.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/README.md
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md

## 7. Learn whether a change is worth making

The first structured pilot contained useful alternatives, but learned selection remained inconclusive. We tested a direct idea: train the evaluator to predict whether a candidate improves on the policy’s own nominal motion. The input is the difference between predicted candidate features and predicted nominal features, and the target is the paired difference in terminal success. Nominal has score zero, so an alternative must predict a positive gain to replace it. We also fit an absolute-success model using the same features and data. That gives us a matched control for the new objective.

Timing: 1:00; cumulative 8:25.

Q&A — fitted heads: both use frozen visual predicted features averaged over six candidate steps and the same source data and feature scaling. The relative head is a ridge-linear map with no intercept. The absolute head uses an intercept and an absolute-success target. Refitting under a paired target changes the weights; subtracting a nominal constant from an otherwise unchanged score would leave its ranking unchanged.

Q&A — training and scope: all 40 previously inspected sources became development data, with source-held-out folds selecting regularization. The test uses 64 disjoint fresh sources. Development relative MSE barely improved on zero prediction. This comparison tests the full relative formulation; it does not isolate label centering from every other consequence of the regression setup.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/README.md

## 8. The new scorer did not show a clear benefit

On the fresh test, the relative model did not establish a gain. Nominal succeeded 85.74 percent of the time, the relative model 84.57 percent, and the matched absolute model 84.18 percent. The relative model changed the action in 53 of the 64 states. Some changes helped: it rescued 14 outcomes that failed under nominal. But it also lost 20 outcomes that nominal had completed successfully. The uncertainty still allows either benefit or harm. What we can say is that this particular model, trained on these data and evaluated on these motions, did not demonstrate better action selection.

Timing: 1:30; cumulative 9:55.

Q&A — paired effects: the primary relative-minus-nominal difference is −1.17 pp [−6.45, +3.52]. Relative-minus-matched-absolute is +0.39 pp [−4.69, +5.47]. Neither interval establishes useful gain, equivalence or reliable harm. Fourteen rescues and twenty losses are paired outcomes among 512 source–future positions, not 34 independent source changes. Source means improve in six, worsen in five and tie in 53.

Q&A — action ordering and opportunity: relative conditional concordance is 49.4% [41.2, 57.6] across 24 variable banks. Privileged opposite-half selection reaches 88.09%, +2.34 pp [0, 5.47] over nominal. It uses outcome labels unavailable to deployment. The new relative head has its first fresh test here; this result does not invalidate the separate positive Can result.

Q&A — verification: the full fresh64 cohort has eight paired futures per source, no early successes and the frozen 18-slot bank. The unchanged standalone Linux audit passed; downloaded raw-file hashes and an independent local statistical calculation also passed. All original methods and the original primary remain reported.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## 9. More options did not give a clear improvement

We also asked whether offering more choices helps. Using the same fresh data, we expanded the fixed bank from six to eighteen logical slots along balanced orders specified in advance. None of the three original selectors established an improvement. The reference that can use held-out outcome labels rose only slightly, from 87.45 to 88.09 percent. So adding options to this bank was not enough to show a learned gain. This is a test of available candidate sets, rather than an optimizer taking more adaptive search steps.

Timing: 1:00; cumulative 10:55.

Q&A — design: average over all 24 balanced expansion orders, preserving nominal and neutral. At K=2 those two slots are exact executable duplicates, so there is only one distinct motion. Orders and eight futures stay nested within the same 64 sources; the curve is a prespecified secondary analysis, not another independent validation. It evaluates native, Foresight reconstruction and FIERCE-inspired, not the new relative head.

Q&A — estimates: six-to-eighteen changes are native −0.54 pp, Foresight −1.07 pp and FIERCE-inspired −0.44 pp; all paired intervals include zero. Privileged change is +0.63 pp [0, 1.71], also not a reliable gain. The interpretation that useful extra options must be recognized is motivation for further work, not a universal law proved by this curve.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/protocol.json

## 10. Action search and scoring have to fit together

The main contribution is a way to test the evaluator and the motions it is asked to choose together. We found a useful case on Can, and a replicated reduction in that advantage on unfamiliar motion shapes. On Square-Narrow, full-bank evaluation exposed both limited observed opportunity and weak ordering. A fresh test of a relative target and a larger fixed candidate set did not establish an improvement. The next focused question is whether matched training on both motion families improves ordering on fresh states while the motion bank stays fixed. Throughout, the practical test remains the same: does the selected action improve on what the policy would already have done?

Timing: 1:05; cumulative 12:00.

Q&A — synthesis: these related studies use different settings and cohorts; they do not form a factorial experiment. Representation, training support, supervision, the scoring objective, candidate opportunity, finite outcome labels and continuation recovery can all contribute. The evidence separates observed opportunity from ordering diagnostics without uniquely explaining every null result. Beating uniform selection alone does not establish useful policy improvement.

Q&A — next study: hold the motion bank, continuation and evaluation fixed while matching training exposure across families and keeping evaluation states fresh. Once the model trains on the previously held-out family, that family is no longer held out in the motion-family sense. This is a proposed controlled study, not a completed result or an experiment launched for the presentation.

Close: the deliverables are the verified paired-action testbed, the restricted positive case with a transfer limit, and the honest fresh test of a proposed remedy. The core talk ends at twelve minutes; the two optional slides support questions about the complete result table and adaptive search.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## 11. All methods on the same 64 test states

This table shows every selector on the same fresh 64-state bank. It makes the main result easier to place: nominal is 85.74 percent, and none of the learned alternatives shown here establishes an improvement over it. The last two rows answer a different question because they can use outcome labels. They show some measured opportunity in the bank, but they are not methods we could deploy. The uniform row is an expected mixture across candidates, rather than a separately executed random choice for each state.

Optional timing: allow 1:15 for the table or the specific question; outside the 12:00 core.

Q&A — union table: nominal 85.74%, neutral replan 85.74%, relative head 84.57%, matched absolute head 84.18%, native critic 83.40%, Foresight reconstruction 81.64%, FIERCE-inspired 83.79%, uniform expected 83.46%, opposite-half selection 88.09% and same-bank hindsight 89.45%. All rows use the same 64 sources, eight paired futures and 18 logical slots. Neutral and nominal are executable-identical. Logical-slot multiplicity remains in uniform expectations.

Q&A — effect uncertainty: relative-minus-nominal remains the primary, −1.17 pp [−6.45, +3.52]. Relative-minus-absolute is +0.39 pp [−4.69, +5.47]; relative-minus-native +1.17 pp [−3.32, +6.05]; relative-minus-Foresight +2.93 pp [−3.13, +9.18]; relative-minus-FIERCE-inspired +0.78 pp [−4.10, +5.66]. These comparisons do not establish superiority. The secondary intervals are unadjusted and cannot replace the primary.

Q&A — starred rows: opposite-half selection chooses with four futures and evaluates on four, then swaps. Same-bank hindsight chooses and evaluates using the same eight labels and is optimistic. Both use unavailable outcome information; neither is a true oracle or a guaranteed upper bound on all search opportunity.

Q&A — why the earlier 32-state pilot looked better: nominal was 69.14%, Foresight 70.70% and privileged opposite-half selection 78.91%. Foresight-minus-nominal was already inconclusive, +1.56 pp [−3.52, +7.81], as was its original primary against uniform, +2.13 pp [−1.82, +6.73]. The 78.91% result was never a deployable method. Privileged gain was +9.77 pp [0.78, 20.31] across that pilot, with improvement in 4/32 sources; fresh64 gain is +2.34 pp [0, 5.47], with improvement in 3/64. Different nominal rates describe different cohorts and do not prove a randomized change in difficulty or a generator effect.

Q&A — separate cohorts: the inspected 32 pilot sources plus eight development sources became the 40-source training/development set for the new heads. They are not pooled with fresh64. The relative head has its first fresh test on fresh64. The earlier privileged six-to-eighteen candidate-size change was +5.08 pp [−0.20, 11.72], compared with +0.63 pp [0, 1.71] on fresh64; neither excludes zero. The more favorable pilot trend does not replace the fresh result.

Q&A — baseline labels: native critic is the released Mulligan min-Q reference. Foresight is a declared visual reconstruction, and FIERCE-inspired is a shared-feature risk/progress adaptation with privileged training supervision. They are not three complete reproductions of published benchmark systems, and different inputs and training histories limit causal comparisons between paradigms.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/results.json
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## 12. Did adaptive search help?

We did run a separate small test of adaptive search on Can. Here the search changes just one scalar correction to the policy’s motion. A five-point grid, a denser uniform search and adaptive CEM all selected useful corrections compared with nominal. But when we compare the two methods allowed the same 37 score queries, CEM is only 0.20 percentage points higher, with uncertainty on both sides of zero. So this study shows useful corrections, while leaving the benefit of adaptivity unresolved.

Optional timing: allow 1:10 for this experiment; outside the 12:00 core. Showing both optional slides brings the planned total to 14:25.

Q&A — protocol: 64 fresh Can sources and eight paired futures, with one world-x correction amplitude for an eight-command chunk bounded within ±1 cm. The same frozen object-centered scorer evaluates Grid-5, evenly spaced Uniform-37 and CEM-37. CEM uses five anchors plus 32 adaptive proposals. Candidate choices are locked before simulator outcomes, so outcome feedback does not guide search.

Q&A — results: nominal 56.05%, Grid-5 67.97%, Uniform-37 70.12% and CEM-37 70.31%. CEM-minus-Grid-5 is the primary comparison, +2.34 pp [−1.17, +6.64]. CEM-minus-equal-budget-Uniform-37 is +0.20 pp [−1.95, +2.15]. All three selectors improve on nominal in their paired comparisons, but those improvements cannot be attributed specifically to adaptivity. Absence of a clear difference is not equivalence.

Q&A — limits: this is one correction parameter, one frozen scorer and one prespecified optimizer random stream per source, separate from the fixed GTDynamics bank. Only final selected actions were simulated. The study does not establish execution success at intermediate search budgets, transfer to other tasks, or resistance to score exploitation. Futures remain nested in 64 source units, and secondary intervals are unadjusted.

Sources:

- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/RESULTS.md
