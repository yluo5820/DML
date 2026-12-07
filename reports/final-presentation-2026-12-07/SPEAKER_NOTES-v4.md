# From failure prediction to action selection

Ten slides for a 12-minute talk. Slides 11 and 12 are optional.

## 1. From failure prediction to action selection

Suppose a robot is reaching for a can and a detector flags the grasp as risky. Should the robot shift its approach, or keep the action its policy proposed? To answer that, the detector needs to say which action is more likely to finish the task. We tested what happens when we use learned scores to make that choice.

[If asked about the contribution] We can replay alternatives at the same state and measure how much a scorer’s choice changes success. That let us identify a gain on one family of actions and test whether it carried over to a different family.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## 2. A state-only detector gives every action the same score

Our first result shows why predicting failure and choosing an action need separate tests. A small network that saw only the robot state had the highest failure-detection AUROC among the seven scores we tested. It could distinguish some difficult episodes from easier ones.

But look at the three candidate actions. [Point to the tied scores.] The network receives the same state for all three, so it assigns exactly the same risk. Our tie rule keeps the original policy action. That happened in all 1,024 test episodes. The detector identified risk, but never changed the robot’s behavior. We therefore need an action-aware model, and an evaluation that measures whether its choices actually help.

[If asked about the metric] AUROC measures how often a failed rollout receives higher risk than a successful one, with half credit for ties. The state model reached 0.648. Selected and nominal actions both succeeded in 604 of 1,024 episodes, or 59.0%.

Sources

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#seven-score-fresh-replication-verified--november-3-2026

## 3. We replay each candidate from the same saved state

Here is how we test an action choice. An action chunk is a short sequence of robot commands. We pause the policy, save the simulator state, and branch from that exact state. One branch executes the policy’s original chunk. The others execute alternatives. After each chunk, the same frozen policy resumes.

[Trace one branch to the outcome.] We match continuation randomness and the deadline across branches. The scorer must choose before seeing those outcomes. We can then compare its task success directly with keeping the original action.

We repeat this across independent starting states. Several continuations from one state improve our estimate for that state; they do not become extra independent episodes. We average within each state and use paired comparisons across states. This lets us ask both whether useful alternatives were present and whether the scorer found them. We start with the Can task.

[If asked about the outcome-informed reference] It selects with half the rollout labels and evaluates on the other half, then swaps. It uses information unavailable to the robot. Same-bank hindsight reuses the same labels for selection and evaluation, so it is optimistic. Neither is a guaranteed upper bound on possible improvement.

[If asked about the comparisons] Can uses a diffusion policy; square-nut assembly uses the released Mulligan controller. We do not pool their results. Uncertainty resamples complete starting states, keeping repeated futures nested. We retain allocated early successes and fallback actions; identical commands share simulation while keeping their logical weights.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json

## 4. The gain on lateral pulses shrank on S-bends

Here we compare two ways to describe the same proposed action. One scorer uses absolute coordinates. The other subtracts the object’s position, while keeping the world axes fixed. Both are frozen before this test.

[Point to the familiar motions.] On lateral pulses seen during training, object-centered scoring works well: 75.6 percent success, compared with 69.1 percent for absolute coordinates. That is a 6.45 percentage-point advantage. It also improves on simply keeping the original policy action.

Now look at the unfamiliar S-bends. We change the motion family while testing the same 128 starting states. Object-centered success is 63.7 percent, versus 65.4 percent for absolute coordinates. The frame comparison has changed from plus 6.45 to minus 1.76 points. [Pause.] The paired change is minus 8.20 points, and its interval excludes zero.

That gives us evidence of a transfer limit for these frozen scorers. It does not tell us that coordinates alone caused the loss: the bends also offered less measured opportunity to improve. To understand that second issue, we next look inside the policy’s candidate bank on square-nut assembly.

[If asked for intervals] Centered minus absolute is +6.45 pp [2.54, 10.74] on pulses and −1.76 pp [−6.05, 2.34] on bends. The paired change is −8.20 pp [−14.26, −2.34]. Centered minus nominal on pulses is +9.18 pp [3.13, 15.23].

[If asked what else changed] Outcome-informed gain over nominal falls from 8.33 to 3.52 pp. The original models retain different selected training iterations. This is motion-family transfer within Can, with four futures nested in each state; the earlier 64-state cohort remains separate. We reproduced committed statistics, without independently rerunning the external models or trajectories.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## 5. All 32 proposals tied at 101 of 128 states

For square-nut assembly, we first let the policy generate the alternatives itself. At each saved state it proposed 32 chunks. We evaluated every chunk, using sixteen matched continuations, so we could see what was available before judging the selectors.

[Point to the three groups.] At 89 states, every observed trial succeeded. At twelve, every trial failed. Together, that is 101 of 128 states where the observed outcome was uniform across the bank. Only 27 states had different candidate success rates. In most of this sample, changing which proposal we chose could not change the recorded outcome.

Even the reference that uses separate rollout outcomes to choose an action improved average success by less than one percentage point over the native critic. On the variable states, learned ordering was also weak. So there are two questions: does the bank contain useful differences, and can the model recognize them? This motivated generating motions with deliberate physical differences, instead of relying only on more samples from the same actor.

[If asked about the rates] Native selection is 80.86%, Foresight reconstruction 80.47%, FIERCE-inspired 79.39%, and the outcome-informed reference 81.74%. Reference minus native is +0.88 pp [−0.20, 2.20]. No visual selector established a gain over native.

[If asked about weak ordering] Among variable banks, concordance is 55.2%, 54.7%, and 46.9%; every interval includes 50%. Separate outcome halves agree at about 62–64%, although their informative-state counts differ. This expands a previously inspected cohort; it is not fresh replication, and uniform observed outcomes do not prove that no better action exists.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## 6. Two ways to refine the policy’s next six commands

The policy now supplies a reference for the next six commands, about three tenths of a second. We edit the desired end-effector positions in two ways. [Point to the endpoint shift.] First, we move the end of that short path slightly sideways. [Point to the bend.] Second, we bow the middle of the path outward and bring the planned endpoint back toward nominal. These drawings show requests, not measured robot trajectories.

GTDynamics computes a joint-space reference using kinematics, limits and smoothness. We then convert it into commands for the original controller. Rotation, gripper commands and timing stay fixed. After that short change, the policy resumes as before.

The complete bank contains eight shifts, eight bends, the original motion and a neutral replan. We score this fixed set and choose one; the learned score does not guide an adaptive search. This gives us interpretable alternatives, but still leaves the central learning problem: how should the scorer decide that a change is better than the motion the policy already proposed?

[If asked about magnitudes and controls] The probes use ±x and ±y directions at 2.5 or 5 mm requested RMS translation. The intervention is at step 60, with deadline 400. Neutral replan is executable-identical to nominal, and failed constructions keep a nominal fallback slot.

[If asked what construction guarantees] It provides a kinematic reference and a checked controller conversion, not general contact or collision feasibility. These states differ from the actor-bank cohort, so their success rates cannot establish that this generator is superior.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/README.md
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md

## 7. Should we predict success or the gain from switching?

Here is the difference between the two targets. Suppose a candidate succeeds in six of eight trials, while the original chunk succeeds in seven. [Point between the two labels.] Its absolute-success label is 75 percent. Its improvement label is minus 12.5 percentage points. These are illustrative numbers: the same candidate looks reasonably successful, but worse than what we already had.

We fit one model to absolute success and another to paired improvement, using the same visual features and forty development states. The relative model sees candidate-minus-nominal features. Nominal has score zero, and an alternative must score higher to replace it. We then freeze both models and test on new states.

[If asked whether this just subtracts a score] No. The paired target changes the fitted weights. The relative ridge head has no intercept; the matched absolute head has one. Both use the same features, scaling and development data. Regularization uses held-out development states; the test has 64 disjoint states. This tests the whole relative formulation.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/README.md

## 8. The scorer rescued 14 failures and lost 20 successes

[Point to nominal, then relative.] The original policy chunk succeeds 85.74 percent of the time. Choosing by predicted improvement gives 84.57 percent. That is 1.17 percentage points below the original policy. The matched absolute scorer reaches 84.18 percent, so the two fitted objectives are also close.

The relative scorer changed the action in 53 of 64 states. Across the paired rollouts, it rescued fourteen outcomes that failed under nominal, but lost twenty that nominal completed successfully. [Pause at the rescue/loss comparison.] It was changing decisions, yet the losses outweighed the rescues.

The uncertainty matters: the interval for relative minus nominal runs from about minus 6.45 to plus 3.52 points. We have not established a gain, equivalence, or reliable harm. This is a fresh negative or inconclusive result for this particular feature set and training procedure. We then asked a separate question using the same recorded bank: would exposing the selectors to more candidates help?

[If asked about counting] Fourteen rescues and twenty losses are repeated rollout outcomes, not 34 independent states. State-average success improves in six, worsens in five and ties in 53. The matched-absolute comparison is +0.39 pp [−4.69, 5.47].

[If asked about remaining opportunity] The outcome-informed reference reaches 88.09%, a +2.34 pp change [0, 5.47]. Relative-score concordance is 49.4% [41.2, 57.6]. The 64-state result passed the unchanged audit and independent statistical checks; an audit-only recovery fixed log placement and added no scientific trials.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## 9. The larger candidate sets yielded no clear gain

Follow the curves from six to eighteen candidate slots. [Trace the horizontal range.] This analysis uses the three original learned selectors: the native critic, Foresight reconstruction and FIERCE-inspired. It does not include the new relative head.

None of the three established a gain as more choices became available. The outcome-informed reference increased by about 0.63 percentage points, from 87.45 to 88.09 percent, but its interval also touches zero.

We fixed balanced expansion orders before inspecting these fresh outcomes. Every point reuses the same states and recorded rollouts. These are larger subsets of a fixed bank, not extra independent tests or adaptive optimization steps. Offering more options did not, by itself, solve selection here.

[If asked for changes] Native, Foresight and FIERCE-inspired change by −0.54, −1.07 and −0.44 pp; all three intervals include zero. The reference changes by +0.63 pp [0, 1.71]. There are 24 balanced orders nested within 64 states. At two slots, nominal and neutral are identical command sequences.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/protocol.json

## 10. What limited action selection in these experiments?

Two things stood out. On the square-nut task, switching among the policy’s proposals usually made no difference in the rollouts we observed. In the can task, a scorer that ranked lateral pulses well lost its advantage when we asked it to rank S-bends. So the actions we generate affect both how much the robot can gain and how well a scorer can recognize a useful change.

Our relative target and larger fixed banks did not establish a fresh gain. A useful next comparison is therefore specific: train each frame-based scorer on familiar motions alone or on both families, with matched supervision and fitting budgets. Keep the evaluation bank and continuation fixed, and test new states. That would test training coverage more directly. The criterion remains whether the chosen motion improves on the policy’s own action.

[If asked what this establishes] These are related studies, not one factorial experiment. They separate observed opportunity from ordering without identifying one cause for every null result. The matched-training comparison is proposed work. Once a family enters training, only the evaluation states remain held out in that sense.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## 11. How did the other selectors compare?

This table puts the new scorers alongside all the other methods on the same fresh bank. Start with the original chunk at 85.74 percent. The relative head reaches 84.57 percent, the absolute head 84.18 percent, and none of the other learned selectors establishes an improvement over the original action.

The starred rows have a different role. The opposite-half reference chooses with four rollout outcomes and evaluates on four others, then swaps. It reaches 88.09 percent. Same-bank hindsight chooses and evaluates on the same labels, so its 89.45 percent is optimistic. Neither row is a deployable method.

Uniform expected averages over the logical candidate slots; it is not another independently sampled controller. All these rows share the same sixty-four starting states and eight nested futures. The full table helps distinguish a measured opportunity in the bank from a learned model that can reliably use it.

[If asked what the baseline names mean] Mulligan is the released actor and min-Q critic. Foresight is our declared visual future-prediction and risk reconstruction. FIERCE-inspired uses shared risk/progress features and privileged progress labels during training; it does not reproduce the unavailable Cosmos/Robometer system. Their different inputs and training histories limit causal comparisons.

[If asked why the earlier pilot looked better] In the separate 32-state pilot, Foresight was 70.70% versus 69.14% nominal: +1.56 pp [−3.52, 7.81], already inconclusive. The 78.91% result used outcome labels. That pilot became development data, not part of the fresh test. Different nominal rates do not prove a controlled change in task difficulty.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/results.json
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## 12. Did adaptive search help at the same budget?

This separate Can experiment asks about adaptivity itself. We adjust one sideways correction amplitude and give two searches the same budget of 37 calls to the frozen scorer. Uniform search spreads those calls evenly across the range. The cross-entropy method uses early scores to decide where to sample next. Neither receives simulator outcomes while searching.

Both find useful corrections: about 70 percent success, compared with 56 percent for nominal. But CEM is only 0.20 percentage points above equal-budget uniform search. Its paired interval runs from minus 1.95 to plus 2.15 points. That leaves the advantage of adaptive allocation unresolved.

This is one correction parameter on Can, separate from the fixed structured bank. It motivates the equal-budget control for richer searches; it does not establish how those searches would behave.

[If asked about the primary comparison] CEM minus the five-point grid is +2.34 pp [−1.17, 6.64]. Success rates are nominal 56.05%, grid 67.97%, uniform 70.12% and CEM 70.31%. Each estimate uses 64 states with eight nested futures; secondary intervals are unadjusted.

[If asked about search limits] The amplitude stays within ±1 cm over eight commands. CEM uses five anchors plus 32 adaptive proposals and one prescribed random stream per state. We simulated only final selected actions, so we cannot claim execution gains at intermediate search budgets or robustness to score exploitation.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/RESULTS.md
