# Failure prediction for robot action selection

Speaker notes for the 12-minute final presentation. Slides 14 and 15 are optional for questions.

## 1. Failure prediction for robot action selection (0:00–0:15)

When can a failure detector help a robot choose its next action? We started with a detector benchmark and followed that question into action search and policy refinement.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#relationship-to-the-original-proposal

## 2. Background and motivation (0:15–1:05)

Consider a robot reaching for a can. Its learned policy has handled many similar grasps, but this time the fingers are closing while the can is off-center. A detector might recognize that the grasp is going wrong.

An alarm can prompt a human takeover. If the robot has to choose a correction, we need to know whether reaching farther, shifting sideways, or keeping the original action is more likely to work. That distinction motivated our experiments.

[If asked about the early score families] The seven-score study includes adapted diffusion-loss scoring, FAIL-Detect RND and logpZO components, and custom state, action, temporal and predictive models. The novelty scores and supervised models had different training data and access to failure labels. These are component comparisons, not complete reproductions of the published monitoring or policy-learning systems.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/presentation-detector-2026-10-29/README.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md#main-question-and-chosen-direction

## 3. Related work and experimental baselines (1:05–1:50)

The first two papers gave us three scores for pick-and-place. Diff-DAgger asks whether the policy is uncertain enough to need an expert. FAIL-Detect asks whether the robot is doing something unfamiliar. We used those scores alongside four networks we trained ourselves.

For assembly, Mulligan already ranks proposed actions with a critic. Foresight monitors the visual consequences of a planned action. FIERCE uses progress and failure feedback during training. We used Mulligan’s released controller, reconstructed the Foresight scorer, and built a FIERCE-inspired scorer. We then asked each to choose from the same actions.

[If asked about the seven scores] Diff-DAgger supplied the denoising-loss idea. From FAIL-Detect we adapted random network distillation (RND) and the flow-based novelty score logpZO. Our four predictors were a state-only MLP, a state-plus-action MLP, a temporal GRU, and a predictive GRU with auxiliary future prediction. Their inputs and training supervision differ.

[If asked about paper fidelity] We used the released Mulligan actor and DIVL critic with its minimum-Q choice rule. The paper also studies where to collect additional human interventions. Our Foresight reconstruction uses an action-conditioned visual predictor and a learned failure readout. Our FIERCE-inspired implementation uses simulator-derived progress targets and candidate-dependent risk. The paper uses its evaluator to train a specialist that acts on its own at deployment.

[If asked about controls] Keeping the original action measures whether switching actually helps. The expected success under uniform choice measures what picking without a scorer would achieve on the same candidates. An outcome-informed selection is a separate diagnostic that uses simulator results unavailable to a deployed controller.

Sources for preparation

- Lee, Kang and Kuo. Diff-DAgger: Uncertainty Estimation with Diffusion Policy for Robotic Manipulation. ICRA 2025. https://arxiv.org/abs/2410.14868
- Xu et al. Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies. 2025. https://arxiv.org/abs/2503.08558
- Ankile et al. Mulligan: Performance-Guided Data Collection for Efficient On-Robot Learning. 2026. https://arxiv.org/abs/2610.05882
- Zhang et al. Foresight: Failure Detection for Long-Horizon Robotic Manipulation with Action-Conditioned World Model Latents. 2026. https://arxiv.org/abs/2606.23085
- Tan et al. FIERCE: From Generalist Robot Policies to Fast Specialists via Progress-Failure Feedback. 2026. https://arxiv.org/abs/2609.18651
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/presentation-action-utility-2026-10-29/RESULTS.md

## 4. Problem statement (1:50–2:40)

Formally, we fix a policy, an observed history and a remaining task deadline. A candidate is a short command sequence. We want the probability of finishing the task if we execute that sequence now and then resume the same policy. The decision objective is improvement over the policy’s own proposal.

We asked what information a detector needs to distinguish those consequences, and how to use it. We compared natural failure prediction with action choice, tested whether training on several branches from one state helps, and checked whether a scorer can rank an unfamiliar family of actions.

[If asked about H1/H2/H3] H1 is the evaluation gap between natural-rollout metrics and same-state action decisions. H2 concerns multiple branches versus more independent states at comparable cost. H3 concerns transfer beyond the training intervention generator. Timing is a separate diagnostic. The later H3 experiment tests transfer of a coordinate-frame advantage with branch supervision shared by both models; it does not isolate the effect of branch supervision itself.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#relationship-to-the-original-proposal
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#broader-mechanistic-problem-statement--november-3-2026
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md#main-question-and-chosen-direction

## 5. Experimental approach (2:40–3:45)

We pause the policy and save the simulator and controller state. Each candidate branches from that snapshot. We execute its short sequence, then let the original policy finish. Each branch has the same deadline and matching random seeds. The score must choose before any outcome is visible.

[Trace one branch.] We measure whether the choice succeeds more often than the original action. Multiple continuations estimate success at that particular state. Each starting state contributes one paired comparison. As a diagnostic, we can also select with outcomes from one set of rollouts and evaluate on another.

We apply this design to a Panda robot picking up a can and placing a square nut on a peg. The tasks use different policies, so we compare successes within each task.

[If asked about privileged diagnostics] Opposite-half selection chooses with one half of the outcome labels and evaluates on the other, then swaps. Same-bank hindsight reuses the labels and is optimistic. Neither is available to the deployed scorer or a guaranteed upper bound on all possible improvement. Allocated early successes and nominal fallbacks remain in the denominator; identical commands share simulation while retaining logical-slot weights.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/presentation-action-utility-2026-10-29/README.md
- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md

## 6. Results of the detector benchmark (3:45–5:05)

Our early study compared seven scores on natural failure prediction and on choosing among three policy samples. It began with 256 natural episodes and a separate 256-state action test. The predictive GRU improved selected-action success by 5.86 percentage points over nominal. That was encouraging, but its advantage over the otherwise matched temporal GRU was uncertain.

We then froze the scores and ran 1,024 fresh episodes, measuring both endpoints on that same new cohort. [Point to the larger study.] Predictive selection reached 61.33 percent versus 58.98 percent nominal: a smaller 2.34-point gain, whose interval included zero. The temporal GRU achieved exactly the same success count.

The state-only network had the highest observed detection AUROC, 0.648, yet tied every candidate and always kept nominal. This demonstrates why an alarm and an action comparison need different evaluation. It does not prove a general reversal of detector rankings, and the auxiliary predictive objective did not establish an advantage over the matched temporal model.

[If asked for the primary intervals] The 256-state predictive-minus-nominal estimate is +5.86 pp [0.39, 11.33]; predictive-minus-temporal is +0.39 pp [−1.56, 2.34]. In the separate 1,024 cohort, the primary is +2.34 pp [−0.29, 5.08], with 115 rescues and 91 lost successes. Predictive minus temporal is 0.00 pp [−1.27, 1.37]. The cohorts are not pooled.

[If asked for the seven replicated values] Diffusion loss, RND, logpZO, state MLP, action MLP, temporal GRU and predictive GRU respectively have AUROCs 0.478, 0.495, 0.525, 0.648, 0.612, 0.617 and 0.624, with selected successes 622, 603, 604, 604, 623, 628 and 628 out of 1,024. Nominal has 604. Each candidate has only one observed continuation; supervision differs across score families.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/presentation-detector-2026-10-29/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/presentation-action-utility-2026-10-29/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#seven-score-fresh-replication-verified--november-3-2026

## 7. Intervention timing and training data (5:05–6:00)

Two additional diagnostics tested simple explanations for weak selection. First, perhaps the decision comes too late. On Square-Narrow, moving the intervention from step sixty to thirty-six did not establish more improvement over native selection. The earlier-minus-later difference was minus 0.39 percentage points.

Second, perhaps training needs more alternatives from each state. In the matched-budget Can study, both models used the same architecture and success loss, with a common transition cap. Three training actions per state reached 53.13 percent success, versus 56.25 percent for one action per state. Neither result established the intended benefit. The supervision comparison trades broader state coverage for deeper branching; it does not test a relative-improvement loss.

[If asked about timing] The study uses 128 new episode pairs in separate 24, 48 and 56 cohorts. Outcome-informed gain over native is +0.39 pp at step 36 and +0.78 pp at step 60; earlier minus later is −0.39 pp [−1.76, 0.88]. It tests those times and the actor-proposal bank. A shared deadline also changes remaining recovery time. This is not the proposal’s H1.

[If asked about H2 and earlier evidence] The fresh common-cap test uses 64 Can episodes and a 24,000-transition cap per fit. Three minus one is −3.125 pp [−9.375, 3.125]. Both use absolute-success BCE; three-action fits cover fewer states, and actual spend can differ under the cap. The earlier equal-label pilot was exploratory on reused evaluation states: −2.69 pp [−6.77, 1.04]. Neither proves branching is generally harmful.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/intervention-timing-2026-12-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/h2-matched-budget-2026-12-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/branch-supervision-pilot-2026-10-28/README.md
- https://github.com/yluo5820/DML/blob/main/reports/teammate-results-integration-2026-12-07/README.md

## 8. Generalization to a new action family (6:00–7:05)

The geometry study gives a positive case and a transfer limit. One scorer uses absolute coordinates. The other subtracts the object position while keeping the world axes fixed. We test the frozen models on familiar lateral pulses and unfamiliar S-bends in the same 128 Can episodes.

[Point between the families.] On pulses, object-centered success is 75.59 percent versus 69.14 percent for absolute coordinates: a 6.45-point advantage. On bends, the rates are 63.67 and 65.43 percent, so that advantage becomes minus 1.76 points. The paired change is minus 8.20 points, with an interval excluding zero.

The score’s usefulness therefore depends on the motions it encounters. But the bends also offer less measured opportunity to improve. This is evidence of a motion-family interaction, not proof that representation alone caused the transfer loss.

[If asked for uncertainty and units] Centered minus absolute is +6.45 pp [2.54, 10.74] on pulses and −1.76 pp [−6.05, 2.34] on bends; the paired change is −8.20 pp [−14.26, −2.34]. There are 128 independent episodes and four nested continuations per action, not 512 independent episodes. The earlier 64-episode cohort remains separate.

[If asked what else changes] Centered minus nominal on pulses is +9.18 pp [3.13, 15.23]. Outcome-informed gain falls from 8.33 to 3.52 pp across the families. The frozen models retain different selected training iterations. Committed episode statistics were independently reproduced, but external raw trajectories and model execution were not independently rerun during review.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/teammate-results-integration-2026-12-07/README.md#later-h3-replication-reviewed--december7

## 9. Policy-generated candidates (7:05–8:00)

Returning to the assembly baselines, we hold the action proposals fixed and change which scorer makes the choice.

We evaluated all thirty-two actor proposals at each of 128 saved states, with sixteen continuations per proposal. [Point to the bank composition.] At 89 states every observed trial succeeded; at twelve every trial failed. That leaves 101 states with uniform observed outcomes and only 27 with candidate-dependent success rates.

The visual selectors did not establish improvement over native selection, and learned ordering was weak even in the variable banks. The outcome-informed reference gained less than one point. This suggested testing physically structured alternatives, while recognizing that a finite bank cannot show that no better motion exists.

[If asked for results and provenance] Success is native 80.86%, Foresight reconstruction 80.47%, FIERCE-inspired 79.39%, and outcome-informed 81.74%. Reference minus native is +0.88 pp [−0.20, 2.20]. This expands previously inspected states rather than providing fresh replication. Learned concordance is 55.2%, 54.7% and 46.9%, with all intervals including 50%.

[If asked about the method labels] Mulligan selects the highest candidate value after taking the minimum across critic members. Foresight uses action-conditioned visual feature prediction and a causal risk readout. FIERCE-inspired shares trainable risk/progress features and uses privileged progress labels in training; it does not reproduce the unavailable Cosmos/Robometer evaluator or the full policy-training pipeline.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md

## 10. Policy-centered refinement (8:00–9:10)

Our hybrid approach starts from the policy’s next six commands. We either shift the endpoint or bend the path and return toward the nominal planned endpoint. GTDynamics constructs a joint-motion reference, which we convert to the original controller’s commands. The policy resumes after this short intervention. We keep the gripper command and the timing unchanged. That lets us ask a fairly specific question: can the detector recognize a better approach even when every option starts close to what the policy intended?

We then tested a direct learning change: predict improvement over nominal. Using forty development states, we fit a relative head and a matched absolute-success head on the same frozen visual features. The relative head learns from candidate-minus-nominal features and paired outcome differences. Nominal has score zero. An alternative must predict a positive gain to replace it. Both heads are frozen before the fresh test.

[If asked about construction] The bank has eighteen logical slots: nominal, an executable-identical neutral replan, eight endpoint shifts and eight bends. Rotation, gripper commands and timing remain fixed. The requested paths are schematic kinematic references, not proof of general contact or collision feasibility. This is fixed-bank selection, not adaptive optimization driven by the score.

[If asked about labels and the old pilot] If a candidate succeeds in six of eight futures while nominal succeeds in seven, its absolute label is 75% and relative label is −12.5 pp; this is an illustration. The old pilot’s learned Foresight-minus-nominal effect is +1.56 pp [−3.52, 7.81]; its original Foresight-minus-uniform primary is +2.13 pp [−1.82, 6.73]. The inspected pilot states became development data and are not pooled with fresh evaluation.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/README.md
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/README.md

## 11. Results of the refinement experiment (9:10–10:20)

In our first 32 assembly episodes, using outcomes from separate rollouts to choose a refinement raised success from 69.1 to 78.9 percent. The learned visual selector reached 70.7 percent. That gap motivated the fresh comparison of an absolute and a relative prediction target.

On sixty-four fresh states, nominal succeeds 85.74 percent of the time. The relative scorer reaches 84.57 percent, a minus 1.17-point change, while the absolute scorer reaches 84.18 percent. The relative head changes 53 decisions. Across paired futures, it rescues fourteen failures but loses twenty nominal successes. [Pause.] Changing the action did not establish a useful gain.

The final result is therefore bounded: neither fitted target demonstrated better selection than keeping the original action. The uncertainty still permits both benefit and harm.

[If asked for intervals] Relative minus nominal is −1.17 pp [−6.45, 3.52]; relative minus absolute is +0.39 pp [−4.69, 5.47]. State means improve in six, worsen in five and tie in 53. Rescues and losses count nested source–future outcomes, not independent episodes. The complete fresh64 result passed its unchanged audit and independent statistical checks.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/protocol.json

## 12. Discussion and limitations (10:20–11:15)

We also completed a prespecified candidate-size analysis on the same data. From six to eighteen slots, none of the original three selectors established improvement. These are the native critic, Foresight reconstruction and FIERCE-inspired, not the new relative head. The outcome-informed reference rose only 0.63 points, with an interval touching zero.

These experiments do not identify one cause for every null result. They use different tasks, policies and cohorts, and uncertainty is conditional on frozen fitted models. Repeated futures improve within-state estimates without increasing the independent sample size. A null result is not equivalence, and outcome-informed diagnostics are not deployable controllers.

[If asked about the main limitations] Initial seven-score comparisons use unequal supervision and one future per candidate. Later studies remain limited to particular policies, motion families and training sets; secondary intervals are unadjusted. The fresh64 records were independently checked. Teammate review reproduced committed statistics and training accounting without recertifying every external raw rollout or model execution. No general adaptive-search advantage was established.

[If asked about the secondary curve] All 24 balanced expansion orders were fixed before the fresh results. Native, Foresight and FIERCE-inspired change by −0.54, −1.07 and −0.44 pp; every interval includes zero. The privileged change is +0.63 pp [0, 1.71]. Orders and futures remain nested within the same 64 states, and the two-slot bank contains duplicate nominal commands.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md#what-the-completed-work-tells-us
- https://github.com/yluo5820/DML/blob/main/reports/teammate-results-integration-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/README.md

## 13. Conclusions and future work (11:15–12:00)

We conclude that failure information should be evaluated in the decision process where it will be used. Our project built that paired-action evaluation, found a useful restricted case, and tested both supervision and local refinement without requiring a positive result.

The next controlled comparison is specific: train each coordinate-frame scorer on familiar motions alone or on both families, with matched supervision and fitting budgets. Keep the evaluation candidates and continuation fixed, then test new states. This would test training coverage directly. The criterion remains improvement over the action the policy would already execute.

[If asked about next steps] This is proposed work, not a completed experiment. Once a motion family enters training, it is no longer held out as a family; evaluation states must remain fresh. Adaptive search would separately need an equal-cost nonadaptive control, and neither direction requires rewriting the current negative or inconclusive findings.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md

## 14. Appendix A. Assembly results by method (Optional)

This is the complete comparison on the fresh sixty-four-state union bank. Nominal and neutral replan both reach 85.74 percent because their executable commands are identical. The relative head is 84.57 percent, matched absolute 84.18, native critic 83.40, Foresight 81.64 and FIERCE-inspired 83.79. None establishes an improvement over nominal.

Uniform expected is 83.46 percent. It averages across logical slots rather than representing a separately realized random controller. The last two methods use outcome labels: opposite-half selection reaches 88.09 percent, while optimistic same-bank hindsight reaches 89.45 percent. Their role is to describe observed opportunity, not deployable performance.

All rows reuse sixty-four independent states and eight nested futures. The primary remains relative minus nominal. A favorable secondary comparison or subset cannot replace that question.

[If asked about complete differences] Relative minus nominal is −1.17 pp [−6.45, 3.52]; versus absolute +0.39 pp [−4.69, 5.47]; versus native +1.17 pp [−3.32, 6.05]; versus Foresight +2.93 pp [−3.13, 9.18]; versus FIERCE-inspired +0.78 pp [−4.10, 5.66]. All are inconclusive for superiority, and secondary intervals are unadjusted.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/results.json

## 15. Appendix B. Adaptive action search (Optional)

This separate Can study asks whether adaptivity itself helps. We adjust one sideways correction amplitude. Uniform search and the cross-entropy method each receive thirty-seven queries to the same frozen scorer. Uniform search covers the range evenly; CEM uses earlier scores to place later proposals. Neither sees simulator outcomes while searching.

Both reach about seventy percent success, compared with fifty-six percent for nominal. But CEM exceeds equal-budget uniform search by only 0.20 percentage points, with an interval from minus 1.95 to plus 2.15. Useful corrections were found, while an adaptive-search advantage remained unestablished.

This is one parameter, one scorer and sixty-four fresh Can states with eight futures. It motivates the equal-budget comparison for richer searches, without establishing how those searches would perform.

[If asked about the original primary] CEM minus the five-point grid is +2.34 pp [−1.17, 6.64]. Success rates are nominal 56.05%, grid 67.97%, uniform 70.12% and CEM 70.31%. All three selectors improve over nominal in their paired comparisons, but those gains cannot be attributed specifically to adaptivity.

[If asked about scope] The world-x correction stays within ±1 cm over eight commands. CEM uses five anchors plus thirty-two adaptive proposals and one prescribed random stream per state. Only final selected actions were simulated, so intermediate-budget execution gains, task transfer and robustness to score exploitation remain untested.

Sources for preparation

- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/RESULTS.md
