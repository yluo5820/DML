# From failure prediction to action selection

The main talk ends on slide 10 at 12 minutes. Slides 11 and 12 are for questions.

## 1. From failure prediction to action selection

Consider a robot about to reach for a can. A detector might flag the grasp as risky. To change what the robot does, we need to know whether a particular alternative would work better. We keep the learned policy in control, give it a small set of alternatives at one decision, and test how a learned model ranks those alternatives.

Timing: 0:30; cumulative 0:30.

Scope: the contribution is a verified paired-action testbed, a useful result in a restricted motion family, and a fresh evaluation of a proposed remedy. These results do not establish a generally better controller.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## 2. A state-only detector ties every candidate

Our first result illustrates why we evaluate prediction and selection separately. A small neural network that sees only the robot state had the highest failure-detection AUROC of the seven scores we tested. Across episodes, it could identify some difficult situations. Within an episode, all three candidates had exactly the same input and received the same score. Our tie rule kept the policy’s original action every time. We therefore measure what happens when a detector can see the proposed action and is allowed to change it.

Timing: 1:00; cumulative 1:30.

Q&A — AUROC measures how often a randomly chosen failed rollout receives a higher risk score than a successful one, with half credit for ties. The state MLP reached 0.648. The tie rule kept the nominal chunk in 1,024 of 1,024 episodes. Both the selected and nominal arms had 604 successes (59.0%).

Sources

- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PROGRESS.md#seven-score-fresh-replication-verified--november-3-2026

## 3. How we evaluate an action choice

We call a short sequence of robot commands an action chunk. We pause a rollout and save the simulator state. One branch executes the chunk the policy proposed. The other branches start in that same state and execute alternative chunks. After each chunk, the same policy takes over. We match the continuation randomness across branches so we can compare what would have happened for the same starting condition. A scorer chooses its chunk before it sees any outcomes. We compare its final task success with the original policy’s.

Timing: 1:15; cumulative 2:45.

Q&A — settings: Can uses a Panda robot and a diffusion policy for the motion-family and representation study. Square-Narrow uses Panda and the released Mulligan controller for actor proposals and structured refinement. They are separate settings, not a pooled leaderboard or a controlled comparison between tasks.

Q&A — statistical protocol: average future outcomes within each source, then give sources equal weight. Resample complete sources for paired uncertainty, retaining the matched candidate and future outcomes. Rescue/loss counts refer to source–future outcomes; conditional concordance does not make candidate pairs independent samples. Intervals condition on frozen models, banks and observed future panels; secondary intervals are unadjusted. For fresh64 specifically, use 64 allocated sources, eight futures each and 10,000 percentile source-bootstrap draws with seed 2026120604.

Q&A — privileged references: opposite-half selection chooses using one half of the outcome labels, evaluates on the other half, then swaps. For the eight-future studies this means four for choice and four for evaluation. H3 uses all six directed two-versus-two splits of four futures. This reduces same-bank selection bias but remains noisy and unavailable at deployment. Same-bank hindsight chooses and evaluates on the same labels and is optimistic. Neither is a true oracle or a guaranteed upper bound on all possible improvement.

Q&A — inclusion and duplicates: retain every allocated source, early successes and nominal fallbacks in utility. Evaluate identical executable commands once, then map them back to logical slots; uniform expectations retain slot multiplicity. Models and candidate choices are frozen before scientific outcome evaluation. Recorded commands, causal inputs, source/model identities and replay/order checks support the declared comparison.

Q&A — verification boundary: fresh64 passed the unchanged standalone Linux audit, and all 3,285 downloaded raw files matched its passed inventory. Independent local calculations reproduced method means, paired contrasts and ordering diagnostics. The original whole-run hash failure remains preserved; audit-only recovery moved logs outside the checked raw tree and collected no new scientific trials. H3 episode arithmetic was independently reproduced, but its external raw trajectories and model execution were not independently recertified during integration. File locks and timestamps support recorded causal ordering; they are not tamper-proof attestation.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json

## 4. Object-centered scoring helped on lateral pulses

Both models rank candidate action chunks. One uses absolute coordinates and the other subtracts the object’s position while keeping the world axes fixed. On the lateral pulses seen during training, success was 75.6 percent with object-centered scoring versus 69.1 percent with absolute coordinates. When we switched to an unseen S-bend correction, the rates were 63.7 and 65.4 percent. The gap changed by 8.2 percentage points. The bends also offered less measured room for improvement, so this comparison leaves open how much of that shift comes from the scorer and how much from the candidates.

Timing: 1:40; cumulative 4:25.

Q&A — exact estimates: familiar pulse success is nominal 66.41%, absolute 69.14% and object-centered 75.59%; held-out bend success is nominal 66.41%, absolute 65.43% and object-centered 63.67%. Centered-minus-absolute is +6.45 pp [2.54, 10.74] on familiar motions and −1.76 pp [−6.05, 2.34] on held-out motions. The primary paired change is −8.20 pp [−14.26, −2.34]. Familiar centered-minus-nominal is +9.18 pp [3.13, 15.23]. The held-out interval does not prove that benefit is impossible.

Q&A — interpretation: observed candidate opportunity changed too. Split-future outcome-informed gain over nominal is +8.33 pp on familiar pulses and +3.52 pp on bends. The comparison therefore does not isolate representation failure from differences in candidate opportunity. This tests motion-family transfer within Can, not transfer to a new task. Both frozen pipelines share the model-selection recipe but retain different selected training iterations.

Q&A — cohort and provenance: 128 fresh sources, four paired futures per candidate and nine unique candidate commands give 4,608 main rollouts. All sources remain included. The earlier 64-source H3 cohort stays separate. These are Can command templates, not the GTDynamics bends used later. The presentation review independently reproduced committed episode statistics, without recertifying the external raw trajectories or executing the models again.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## 5. 32 policy proposals often produced the same outcome

In square-nut assembly we first used candidates sampled directly from the policy. We rolled out all 32 chunks at each saved state. At 89 states every trial succeeded. At 12 every trial failed. Only 27 states had differences in observed success rates across candidates. Even when a diagnostic could use outcomes from separate rollouts to select an action, average success rose only slightly above the native critic. That led us to try generating alternatives that differ in a physically interpretable way.

Timing: 1:30; cumulative 5:55.

Q&A — baseline names and provenance: Mulligan is the released actor and native critic; take each candidate’s minimum value across critic members and choose the highest. It is a value-based reference, not a calibrated failure probability. Foresight reconstruction combines frozen visual encoding, an action-conditioned future-feature predictor and a causal failure readout, with declared reconstruction choices and a candidate-ranking transfer rule. FIERCE-inspired is our visual risk/progress adaptation with shared trainable features and privileged progress labels during training. It does not reproduce the unavailable Cosmos/Robometer evaluator or the complete published policy-training pipeline. Inputs, targets and training histories differ, so the comparison does not isolate the causal effect of a whole paradigm.

Q&A — success rates: native 80.86%, Foresight reconstruction 80.47%, FIERCE-inspired 79.39% and privileged opposite-half selection 81.74%. Privileged-minus-native is +0.88 pp [−0.20, 2.20]. Neither visual selector established an improvement over native; the FIERCE-inspired adaptation underperformed native here, which is not a result about the published FIERCE system.

Q&A — ordering: conditional concordance is native 55.2%, Foresight 54.7% and FIERCE-inspired 46.9%; all corresponding intervals include 50%. Opposite outcome halves order one another at about 62–64%, suggesting partly repeatable action signal. The outcome-half calculations use 23 or 25 informative sources, compared with 27 for learned scores.

Q&A — limits: this is a full-bank expansion of a previously inspected cohort, not an independent fresh replication. Identical observed outcomes in a finite bank do not prove zero true action effects or that no better motion exists. These findings motivate testing both candidate construction and scoring; they do not identify one cause.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## 6. Generating candidates around the policy trajectory

The policy gives us the reference trajectory for the next six commands. We perturb the desired end-effector positions in two ways. In one family we shift the endpoint. In the other we bend the path and return to the nominal endpoint. GTDynamics computes a joint-space reference for each request. We convert that reference into commands for the policy’s controller. The diagrams show the requested paths. The gripper command, rotation and timing stay fixed.

Timing: 1:30; cumulative 7:25.

Q&A — bank design: Square-Narrow intervenes at step 60 with deadline 400. The bank has 18 logical slots: nominal, neutral replan, eight endpoint variants and eight path bends. Each family uses ±x/±y probes at 2.5 or 5 mm requested RMS translation. Rotation, gripper bytes, timing and continuation remain fixed. Rejected constructions retain their nominal fallback slots. Neutral replan and nominal are executable-identical in the recorded banks.

Q&A — construction limits: the path pictures are schematics, not measured trajectories. Planned reference motion and controller execution are distinct. GTDynamics supplies a kinematic reference and the bridge uses a robot/static-scene model; this does not establish general contact or collision feasibility, a global optimum, or superiority over simpler generators.

Q&A — scope: this is a fixed bank followed by scoring, not adaptive optimization driven by the learned score. The actor-bank and structured-refinement studies use different cohorts, so their success rates do not isolate an effect of changing the generator.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/README.md
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md

## 7. Two training targets for the action scorer

Our policy already gives us an action we can execute. The absolute scorer estimates how often a candidate will succeed. The relative scorer estimates the change in success if we use that candidate instead of the policy’s original chunk. We train it on paired rollout differences and candidate-minus-nominal features. The original chunk has a predicted gain of zero, so it is retained whenever no alternative scores higher. We freeze both models before evaluating on new states. For illustration, if a candidate succeeds in six of eight trials and the original succeeds in seven, its absolute label is 75 percent and its relative label is minus 12.5 percentage points.

Timing: 1:00; cumulative 8:25.

Q&A — fitted heads: both use frozen visual predicted features averaged over six candidate steps and the same source data and feature scaling. The relative head is a ridge-linear map with no intercept. The absolute head uses an intercept and an absolute-success target. Refitting under a paired target changes the weights; subtracting a nominal constant from an otherwise unchanged score would leave its ranking unchanged.

Q&A — training and scope: all 40 previously inspected sources became development data, with source-held-out folds selecting regularization. The test uses 64 disjoint fresh sources. Development relative MSE barely improved on zero prediction. This comparison tests the full relative formulation; it does not isolate label centering from every other consequence of the regression setup.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/README.md

## 8. The relative scorer changed 53 of 64 decisions

On the held-out states, the original chunk achieved 85.7 percent success. Choosing by predicted improvement gave 84.6 percent. Choosing by predicted absolute success gave 84.2 percent. The relative scorer changed the choice in 53 of 64 states. Across the paired rollouts it converted 14 failures into successes and 20 successes into failures. We could see the scorer changing decisions, but that did not translate into a demonstrated gain over the original policy.

Timing: 1:30; cumulative 9:55.

Q&A — paired effects: the primary relative-minus-nominal difference is −1.17 pp [−6.45, +3.52]. Relative-minus-matched-absolute is +0.39 pp [−4.69, +5.47]. Neither interval establishes useful gain, equivalence or reliable harm. Fourteen rescues and twenty losses are paired outcomes among 512 source–future positions, not 34 independent source changes. Source means improve in six, worsen in five and tie in 53.

Q&A — action ordering and opportunity: relative conditional concordance is 49.4% [41.2, 57.6] across 24 variable banks. Privileged opposite-half selection reaches 88.09%, +2.34 pp [0, 5.47] over nominal. It uses outcome labels unavailable to deployment. The new relative head has its first fresh test here; this result does not invalidate the separate positive Can result.

Q&A — verification: the full fresh64 cohort has eight paired futures per source, no early successes and the frozen 18-slot bank. The unchanged standalone Linux audit passed; downloaded raw-file hashes and an independent local statistical calculation also passed. All original methods and the original primary remain reported.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/verification.json
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/figures/chart-data.json

## 9. More candidates gave no clear gain for the selectors

We also varied how many of the existing candidates the selectors could see. Follow the curves from six to eighteen slots. None of the three original selectors showed a clear gain. The outcome-informed diagnostic rose by about 0.6 percentage points. These are subsets of the recorded candidates, averaged over balanced orders. The policy, rollouts and states are shared across the curve.

Timing: 1:00; cumulative 10:55.

Q&A — design: average over all 24 balanced expansion orders, preserving nominal and neutral. At K=2 those two slots are exact executable duplicates, so there is only one distinct motion. Orders and eight futures stay nested within the same 64 sources; the curve is a prespecified secondary analysis, not another independent validation. It evaluates native, Foresight reconstruction and FIERCE-inspired, not the new relative head.

Q&A — estimates: six-to-eighteen changes are native −0.54 pp, Foresight −1.07 pp and FIERCE-inspired −0.44 pp; all paired intervals include zero. Privileged change is +0.63 pp [0, 1.71], also not a reliable gain. The interpretation that useful extra options must be recognized is motivation for further work, not a universal law proved by this curve.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/protocol.json

## 10. What limits action selection?

Our experiments suggest two questions to ask before using a detector to select actions. First, how often does the choice change task success? On square-nut assembly, most sampled candidate sets produced uniform outcomes. Second, does the scorer rank the particular actions the search will generate? On Can, the object-centered advantage was much smaller on held-out bends than on familiar pulses. A direct next test is to hold the evaluation candidates fixed and vary the action families seen during scorer training. That would help separate the effects of training coverage and the available candidates.

Timing: 1:05; cumulative 12:00.

Q&A — synthesis: these related studies use different settings and cohorts; they do not form a factorial experiment. Representation, training support, supervision, the scoring objective, candidate opportunity, finite outcome labels and continuation recovery can all contribute. The evidence separates observed opportunity from ordering diagnostics without uniquely explaining every null result. Beating uniform selection alone does not establish useful policy improvement.

Q&A — next study: hold the motion bank, continuation and evaluation fixed while matching training exposure across families and keeping evaluation states fresh. Once the model trains on the previously held-out family, that family is no longer held out in the motion-family sense. This is a proposed controlled study, not a completed result or an experiment launched for the presentation.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/h3-held-out-bend-replication-2026-12-07/README.md
- https://github.com/yluo5820/DML/blob/main/reports/visual-fullbank-2026-11-27/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/final-presentation-2026-12-07/OUTLINE.md
- https://github.com/yluo5820/DML/blob/main/RESEARCH_PLAN.md

## 11. Success by selection method

This table places the two new scorers alongside the existing baselines. The relative scorer reaches 84.6 percent and the absolute scorer reaches 84.2 percent, compared with 85.7 percent for executing the original chunk. The starred rows use rollout outcomes to estimate the scope for improvement.

Optional timing: allow 1:15 for the table or the specific question; outside the 12:00 core.

Q&A — union table: nominal 85.74%, neutral replan 85.74%, relative head 84.57%, matched absolute head 84.18%, native critic 83.40%, Foresight reconstruction 81.64%, FIERCE-inspired 83.79%, uniform expected 83.46%, opposite-half selection 88.09% and same-bank hindsight 89.45%. All rows use the same 64 sources, eight paired futures and 18 logical slots. Neutral and nominal are executable-identical. Logical-slot multiplicity remains in uniform expectations.

Q&A — effect uncertainty: relative-minus-nominal remains the primary, −1.17 pp [−6.45, +3.52]. Relative-minus-absolute is +0.39 pp [−4.69, +5.47]; relative-minus-native +1.17 pp [−3.32, +6.05]; relative-minus-Foresight +2.93 pp [−3.13, +9.18]; relative-minus-FIERCE-inspired +0.78 pp [−4.10, +5.66]. These comparisons do not establish superiority. The secondary intervals are unadjusted and cannot replace the primary.

Q&A — starred rows: opposite-half selection chooses with four futures and evaluates on four, then swaps. Same-bank hindsight chooses and evaluates using the same eight labels and is optimistic. Both use unavailable outcome information; neither is a true oracle or a guaranteed upper bound on all search opportunity.

Q&A — why the earlier 32-state pilot looked better: nominal was 69.14%, Foresight 70.70% and privileged opposite-half selection 78.91%. Foresight-minus-nominal was already inconclusive, +1.56 pp [−3.52, +7.81], as was its original primary against uniform, +2.13 pp [−1.82, +6.73]. The 78.91% result was never a deployable method. Privileged gain was +9.77 pp [0.78, 20.31] across that pilot, with improvement in 4/32 sources; fresh64 gain is +2.34 pp [0, 5.47], with improvement in 3/64. Different nominal rates describe different cohorts and do not prove a randomized change in difficulty or a generator effect.

Q&A — separate cohorts: the inspected 32 pilot sources plus eight development sources became the 40-source training/development set for the new heads. They are not pooled with fresh64. The relative head has its first fresh test on fresh64. The earlier privileged six-to-eighteen candidate-size change was +5.08 pp [−0.20, 11.72], compared with +0.63 pp [0, 1.71] on fresh64; neither excludes zero. The more favorable pilot trend does not replace the fresh result.

Q&A — baseline labels: native critic is the released Mulligan min-Q reference. Foresight is a declared visual reconstruction, and FIERCE-inspired is a shared-feature risk/progress adaptation with privileged training supervision. They are not three complete reproductions of published benchmark systems, and different inputs and training histories limit causal comparisons between paradigms.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/relative-refinement-2026-12-06/results.json
- https://github.com/yluo5820/DML/blob/main/reports/policy-refinement-pilot-2026-12-01/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/candidate-set-size-fresh64-2026-12-07/RESULTS.md
- https://github.com/yluo5820/DML/blob/main/reports/paper-baselines-local-2026-11-06/README.md
- https://github.com/yluo5820/DML/blob/main/reports/contribution-decision-2026-11-01/MECHANISM_PLAN.md

## 12. Adaptive search at a fixed scoring budget

In a separate Can experiment we compared two ways to spend 37 calls to the same scorer. Uniform search used evenly spaced correction amplitudes. The cross-entropy method used early scores to decide where to sample next. Both reached about 70 percent task success. The paired comparison did not establish a benefit from allocating those queries adaptively.

Optional timing: allow 1:10 for this experiment; outside the 12:00 core. Showing both optional slides brings the planned total to 14:25.

Q&A — protocol: 64 fresh Can sources and eight paired futures, with one world-x correction amplitude for an eight-command chunk bounded within ±1 cm. The same frozen object-centered scorer evaluates Grid-5, evenly spaced Uniform-37 and CEM-37. CEM uses five anchors plus 32 adaptive proposals. Candidate choices are locked before simulator outcomes, so outcome feedback does not guide search.

Q&A — results: nominal 56.05%, Grid-5 67.97%, Uniform-37 70.12% and CEM-37 70.31%. CEM-minus-Grid-5 is the primary comparison, +2.34 pp [−1.17, +6.64]. CEM-minus-equal-budget-Uniform-37 is +0.20 pp [−1.95, +2.15]. All three selectors improve on nominal in their paired comparisons, but those improvements cannot be attributed specifically to adaptivity. Absence of a clear difference is not equivalence.

Q&A — limits: this is one correction parameter, one frozen scorer and one prespecified optimizer random stream per source, separate from the fixed GTDynamics bank. Only final selected actions were simulated. The study does not establish execution success at intermediate search budgets, transfer to other tasks, or resistance to score exploitation. Futures remain nested in 64 source units, and secondary intervals are unadjusted.

Sources

- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/INTERPRETATION.md
- https://github.com/yluo5820/DML/blob/main/reports/continuous-geometry-2026-11-01/RESULTS.md
