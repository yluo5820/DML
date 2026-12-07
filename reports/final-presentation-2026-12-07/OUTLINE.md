# Final presentation outline

**Working title: When does learned evaluation help refine a robot policy?**

Target **11 minutes 45 seconds**, leaving room to speak naturally within a 10–15 minute slot. The central question is how the candidate motions and the evaluator interact. The evidence includes a positive case, a replicated transfer limitation, and a fresh attempted improvement that did not establish a gain. The contribution is an experimentally grounded diagnosis and a verified policy-refinement testbed; it is not a universally better controller.

Use three main result figures and one secondary curve. Show percentages, counts and experimental scale on slides. Keep uncertainty in speaker notes and the underlying reports, as requested. “No established gain” belongs on the relevant slides so that small point differences are not presented as reliable rankings. Can and Square-Narrow are separate settings, never a pooled leaderboard.

## Core talk

| Slide | Time | Takeaway title | Visual |
|---|---:|---|---|
| 1 | 0:25 | When does learned evaluation help refine a robot policy? | Policy → nearby motions → evaluator → execution |
| 2 | 0:55 | Predicting failure and choosing a better action ask different questions | Same state, three motions, possibly different outcomes |
| 3 | 1:15 | We compare actions from the same saved robot state | Paired branching experiment, with the two task settings labeled |
| 4 | 1:30 | The evaluator advantage shrank on held-out motion shapes | [Can motion-family comparison](figures/h3-motion-transfer.png) |
| 5 | 1:25 | Most actor-proposal banks showed no observed choice leverage | [Square-Narrow bank composition and selectors](figures/actor-bank-diagnostic.png) |
| 6 | 1:15 | Refine the policy motion by shifting its endpoint or bending its path | Two simple path sketches and the planner/controller interface |
| 7 | 0:55 | Learn whether a change is better than keeping the nominal action | Candidate-versus-nominal feature pair and matched control |
| 8 | 1:20 | The fresh test did not establish a benefit from the relative scorer | [Fresh 64-state comparison](figures/fresh64-relative-comparison.png) |
| 9 | 0:55 | Expanding this candidate bank did not establish a learned-selection gain | [Fresh 64-state size curve](../candidate-set-size-fresh64-2026-12-07/candidate-size-curve.png) |
| 10 | 1:00 | Candidate opportunity and reliable action comparisons both matter | Three evidence-backed conclusions and unresolved causes |
| 11 | 0:50 | Evaluate the candidate generator and evaluator together | Contribution, limitation, one future question |

### Slide 1 — The question

**On slide:** “A learned policy supplies a good starting motion. Can a learned evaluator help us find a better nearby motion?” Show the learned policy as both the proposal source and the controller that resumes afterward.

**Say:** “We started from failure prediction, but a warning alone does not tell the robot what to do differently. Our project studies when that information can help improve the next short motion.”

Do not start with implementation history, queue delays, or a list of every detector.

### Slide 2 — Prediction is different from selection

**On slide:** Two questions: “Will this rollout fail?” and “From this same state, which motion is better?” A history-only alarm can distinguish risky situations while assigning every candidate in one situation the same score. An action-conditioned evaluator can distinguish candidates, but still needs to order their consequences correctly.

**Say:** “A detector can be useful as an alarm without being useful as an action selector. We therefore measure what happens after its chosen action, rather than treating a good prediction metric as sufficient evidence.”

**Claim:** Natural-rollout discrimination and action-selection utility are different evaluation targets. Do not claim AUROC is an invalid metric; it answers the first question. RND, logpZO and the early seven-score prototypes are optional background, not the headline benchmark.

**Source:** [Research agenda](../../RESEARCH_PLAN.md), [earlier seven-score replication](../../RESEARCH_PROGRESS.md#seven-score-fresh-replication-verified--november-3-2026).

### Slide 3 — The common experiment

**Visual:** A three-stage flow: original policy rollout → saved decision state and motion alternatives → one selected branch per method, followed by the same continuation policy to success/failure. In the evaluation layer, execute all distinct candidate branches from the same snapshot to measure opportunity as well as learned selection. A deployed selector executes only one branch.

**On slide:** “Same starting state · exact executable candidates · matched continuation randomness · success by the same deadline.” Add a small two-row setting key:

| Setting | Role in the story |
|---|---|
| Can / Panda / diffusion policy | Controlled motion-family and representation case study |
| Square-Narrow / Panda / released Mulligan controller | Actor proposals, visual evaluators, and structured refinement |

**Say:** “We restore the same state, change only the short candidate motion, and then resume the same frozen policy. Paired random streams make the action comparison less sensitive to lucky continuations. We average futures within each source state.”

**Notes:** Source states are the sampling units. Four, eight or sixteen futures do not multiply the independent sample size. No favorable-state replacement; early successes remain in allocated utility denominators. Explain the outcome-informed reference once: choose with outcomes from one half of the futures, evaluate on the other, then swap. It is privileged and unavailable at deployment, not a true oracle or a guaranteed upper bound.

### Slide 4 — Positive case and transfer limit on Can

Use [h3-motion-transfer.png](figures/h3-motion-transfer.png). Keep familiar and held-out motions side by side, with a small sketch of a lateral pulse and an S-bend. These are Can action templates, not the later GTDynamics Square-Narrow bends.

**On slide:** “128 fresh sources · 4 paired futures per candidate · same frozen models and policy.”

| Motion family | Nominal | Absolute-coordinate scorer | Object-centered scorer |
|---|---:|---:|---:|
| Familiar pulse | 66.4% | 69.1% | 75.6% |
| Held-out bend | 66.4% | 65.4% | 63.7% |

**Say:** “This gives us a positive example: object-centered information helped select motions from the familiar family. But its advantage over the absolute representation fell by 8.20 percentage points on held-out motion shapes. The relevant question is therefore whether the evaluator remains useful on the actions we search over.”

**Defensible claim:** The centered-versus-absolute advantage changed across these two candidate families in the fresh paired replication. The familiar-family gain is real evidence of useful selection in this restricted setting.

**Boundary:** Do not say representation failure alone caused the drop. The outcome-informed opportunity also fell, from +8.33 to +3.52 pp over nominal. The bank and scoring contributions are not isolated. This is motion-family transfer within Can, not task transfer.

**Notes:** Centered-minus-absolute: familiar +6.45 pp [2.54, 10.74], held-out −1.76 [−6.05, 2.34]; paired interaction −8.20 [−14.26, −2.34]. Familiar centered-minus-nominal +9.18 [3.13, 15.23]. Four futures are nested in 128 sources; 4,608 main candidate rollouts. Original frozen geometry models use a common selection recipe, but selected training iterations differ. Committed episode statistics were independently reproduced; external raw trajectories/model execution were not independently recertified in this review.

**Source:** Teammate’s latest [128-episode H3 replication](../h3-held-out-bend-replication-2026-12-07/README.md). Use this larger replication in the main talk; keep the earlier 64-source H3 study and original geometry result in backup.

### Slide 5 — Diagnose the full actor bank on Square-Narrow

Use [actor-bank-diagnostic.png](figures/actor-bank-diagnostic.png). Lead with bank composition, then the selector rates. Label the outcome-informed reference “privileged diagnostic.”

**On slide:** “128 sources · 32 actor proposals · 16 paired futures.” Of 128 banks: **89 all success, 12 all failure, 27 with different candidate success rates**. Native selection 80.86%; Foresight reconstruction 80.47%; FIERCE-inspired 79.39%; outcome-informed reference 81.74%.

**Say:** “Here we evaluated the entire bank, not just the actions the methods chose. In 101 of 128 states, every observed candidate continuation had the same outcome. There is less measured room for selection to help on average, although action effects are present in the remaining states. Among those variable states, learned ordering remained weak, while outcomes from separate future halves showed partly repeatable ordering.”

**Defensible claim:** The tested actor bank often offered no observed outcome leverage, and the visual selectors did not establish improvement over native selection. On variable states, learned ordering was weak while ordering measured from separate outcome halves was partly repeatable.

**Boundary:** Neither this finite bank nor its privileged reference proves that no better action exists. These are the same previously inspected 128 sources expanded to full-bank evaluation, not an independent replication. Do not label reconstructed/adapted results as the published papers’ benchmark performance.

**Notes:** Privileged-minus-native +0.88 pp [−0.20, 2.20]. Source-average conditional concordance: native 55.2%, Foresight 54.7%, FIERCE-inspired 46.9%; each interval includes 50%. Opposite outcome halves give about 62–64%, with different informative-source denominators (23/25 versus 27 for learned scores). This motivates investigating both candidate opportunity and scoring, not assigning a single cause.

**Sources:** [Full-bank interpretation](../visual-fullbank-2026-11-27/INTERPRETATION.md), [implementation scope](../paper-baselines-local-2026-11-06/README.md).

### Slide 6 — Policy-centered structured refinement

**Visual:** Draw the nominal short path in gray. One colored path ends slightly to the side; a second bows outward and returns to the nominal planned endpoint. Then show: “target path → GTDynamics reference → original controller commands.” These are schematics, not measured trajectories.

**On slide:** “Keep the learned policy. Change the next 0.3 seconds.” Six commands; translation only. Endpoint shifts and path bends; 18 logical slots including nominal and neutral replan. The policy resumes afterward.

**Say:** “Instead of sampling more of the same actor proposals, we construct specific alternatives around the policy motion. GTDynamics produces a coherent joint-motion reference using kinematics, limits and smoothness. A separately verified conversion turns that reference into commands for the actual controller.”

**Notes:** Square-Narrow at step 60, deadline 400. Eight probes per family: ±x/±y at 2.5 and 5 mm requested RMS displacement. Original rotation/gripper bytes and timing are retained. The neutral replan and nominal are exact duplicates in the recorded banks; rejected scientific constructions retain their slots as nominal fallbacks. Logical slots are not always distinct executable motions.

**Boundary:** This is a fixed structured bank followed by scoring, not learned-score-driven adaptive optimization. GTDynamics supplies a kinematic reference; the controller bridge uses a robot/static-scene model. Neither establishes general contact/collision feasibility, globally optimal actions, or an advantage of GTDynamics over simpler generators. The actor-bank and structured-bank studies use different cohorts, so their success rates do not isolate a generator effect.

**Source:** [Refinement design and conversion](../policy-refinement-pilot-2026-12-01/README.md).

### Slide 7 — An explicit test of improvement prediction

**On slide:** “Predict: is this motion better than keeping nominal?” Candidate predicted features − nominal predicted features → small learned relative head. Beside it: “Matched control: predict absolute success from the same features.”

**Say:** “The first refinement pilot showed useful alternatives, but learned ranking remained inconclusive. We then tested a direct idea: train on the paired change in success relative to nominal, rather than only predicting absolute success. The matched absolute head helps distinguish this idea from simply fitting a new model.”

**Notes:** Both heads use frozen visual predicted features averaged over the six candidate steps. The relative head is a ridge-linear map of scaled candidate-minus-nominal features, with nominal fixed at zero. The matched absolute head uses the same feature map, data and scaling, with an intercept and an absolute-success target. All 40 previously inspected pilot sources became development data; regularization was selected using source-held-out folds. The new test uses 64 disjoint sources. Development relative MSE barely improved on zero prediction; this is an honest weak-signal attempt, not a previously proven method.

**Boundary:** This comparison does not isolate label centering from every other consequence of the regression formulation. Do not call merely subtracting a constant nominal score a new ranking method; the paired target changes fitted weights.

**Source:** [Frozen follow-up and training](../relative-refinement-2026-12-06/README.md).

### Slide 8 — Fresh relative-scoring result

Use [fresh64-relative-comparison.png](figures/fresh64-relative-comparison.png). Show only the three methods needed for the primary question; retain the complete table in backup.

**On slide:** “64 fresh sources · 8 paired futures · same 18-slot bank.” **Nominal 85.74%; relative 84.57%; matched absolute 84.18%.** “Relative versus nominal: 14 rescues, 20 lost successes. No established gain.”

**Say:** “The relative head changed the action in 53 of 64 states. It sometimes rescued failure, but also lost more nominal successes. On the fresh cohort it did not establish an improvement over either nominal or the matched absolute head.”

**Defensible claim:** This fitted relative-target head, with these features, data and motions, did not establish a selection benefit. The result does not invalidate the separate positive Can result.

**Notes:** Primary relative-minus-nominal −1.17 pp [−6.45, +3.52]; relative-minus-absolute +0.39 [−4.69, +5.47]. Those intervals do not establish equivalence or reliable harm. At the source level: 6 improved, 5 worsened, 53 tied. Relative concordance 49.4% [41.2, 57.6] over 24 variable banks. Outcome-informed selection reaches 88.09%, versus 85.74% nominal; +2.34 pp [0, 5.47], a finite-label diagnostic. Original primary, all old methods and all states are retained.

**Source:** [Verified fresh64 results](../relative-refinement-2026-12-06/RESULTS.md), [audit](../relative-refinement-2026-12-06/verification.json).

### Slide 9 — More candidates are not automatically more useful

Use the existing [fresh64 candidate-size curve](../candidate-set-size-fresh64-2026-12-07/candidate-size-curve.png). Emphasize 6→18 slots; the K=2 point is nominal plus an exact duplicate, hence one actual motion.

**On slide:** “Secondary analysis on the same 64 sources.” No established learned gain from 6→18 slots. Outcome-informed reference: 87.45→88.09%.

**Say:** “We also fixed balanced ways to expand the candidate bank. The reference using held-out outcome labels improved slightly, but none of the three original learned selectors established a benefit. A larger search bank is only useful when its extra options can be identified and chosen reliably.”

**Boundary:** The last sentence is the motivating interpretation, not a proof of a universal law. This curve uses the original native/Foresight/FIERCE-inspired selectors; it does not test the new relative head or adaptive optimization. The 24 subset orders and eight futures remain nested within the same 64 sources, not new independent experiments.

**Notes:** Native/Foresight/FIERCE 6→18 changes −0.54/−1.07/−0.44 pp; all intervals include zero. Privileged +0.63 pp [0, 1.71]. All paths and exclusions were fixed before fresh outcomes. Keep the exploratory old32 curve separate; do not pool or substitute it because its trend is larger.

**Source:** [Fresh size analysis](../candidate-set-size-fresh64-2026-12-07/RESULTS.md).

### Slide 10 — What we can conclude

**On slide:** Three statements, each beside the corresponding result thumbnail:

1. **Useful selection is possible in a restricted motion family.** The Can positive case and its replicated transfer gap show why motion-family compatibility matters.
2. **A small average gain can hide both limited opportunity and imperfect ordering.** Full-bank records reveal which states have observed action effects.
3. **Neither this relative target nor a larger fixed bank established a fresh advantage.** Protecting good nominal actions remains central.

**Say:** “We can measure these components separately, but the studies do not yet give one causal explanation for every failure. Representation, training support, supervision quantity, the scoring objective and continuation recovery can all affect the result.”

Do not claim the three experiments form a controlled factorial comparison: they answer related questions with different settings and cohorts.

### Slide 11 — Close on the research contribution

**On slide:** “Study candidate construction and evaluation together.” Below: “Verified paired-action testbed · positive case with a transfer limit · fresh test of a proposed remedy.”

**Say:** “Our conclusion is not that failure prediction is useless, or that optimization automatically improves a policy. It is that the evaluator must be validated on the alternatives the search actually creates. We built a controlled way to test that, found a useful restricted case, and identified where current transfer and selection fail to establish gains.”

**Future question, one line:** “With the motion bank fixed, does matched training on both motion families improve fresh-state ordering on the previously held-out family?” This is a possible next controlled study, not a completed result or a new experiment being launched before the deadline. Learned factors, adaptive score-guided search and richer dynamics planning remain longer-term directions.

## Timing variants

**Ten minutes:** fold slide 7 into slide 8, move slide 9 to backup, shorten slide 3 by 20 seconds and slide 10 by 15 seconds. Keep all three main result clusters and their limits.

**Fifteen minutes:** retain the 11:45 core, then spend up to three minutes on the most relevant backup: why the old pilot looked better; the teammate timing/H2 controls; or equal-budget adaptive search. Use any remaining time for transitions, not more experiments.

## Backup and question preparation

### Why did the earlier apparent advantage vanish?

The old 32-source structured pilot had nominal 69.14%, Foresight 70.70% and privileged outcome-informed selection 78.91%. Foresight's +1.56 pp over nominal [−3.52, +7.81] and its primary +2.13 pp over uniform [−1.82, +6.73] were already inconclusive. **78.91% was never a deployable method.** The outcome-informed improvement involved only 4/32 sources. The fresh64 bank has nominal 85.74%, smaller measured opportunity and improvement from the outcome-informed selector on 3/64 sources. Different nominal rates describe different cohorts; they do not prove a randomized change in difficulty. The relative head is new and this is its first fresh test. None of this erases the positive restricted-family Can result.

Use the [old pilot](../policy-refinement-pilot-2026-12-01/RESULTS.md) next to the [fresh report](../relative-refinement-2026-12-06/RESULTS.md), with visibly separate cohorts. No pooling.

### What exactly are the three literature references?

- **Mulligan:** released native actor and critic; choose among actor proposals using native min-Q. It is a value-based action-selection reference, not a calibrated failure probability.
- **Foresight reconstruction:** frozen visual encoding, an action-conditioned future-feature predictor and a causal failure readout. Paper reconstruction choices and the candidate-ranking transfer rule are declared.
- **FIERCE-inspired:** our visual risk/progress adaptation with shared trainable features and privileged progress supervision during training. It is not a reproduction of the unavailable Cosmos/Robometer evaluator or the paper’s policy-training pipeline.

These methods differ in inputs, targets and training histories. Their common-task comparison does not isolate a whole paradigm's causal effect. See [implementation details](../paper-baselines-local-2026-11-06/README.md) and [original mechanism/literature map](../contribution-decision-2026-11-01/MECHANISM_PLAN.md).

### Teammate controls on timing and data allocation

[Timing](../intervention-timing-2026-12-06/README.md): 128 new Square-Narrow episode pairs across three cohorts, native plus 15 actor alternatives and eight futures. Privileged gain +0.39 pp at step36 versus +0.78 at step60; earlier-minus-later −0.39 [−1.76, +0.88]. No established benefit from moving this particular intervention earlier. It does not test every time or the GTDynamics bank.

[H2 data allocation](../h2-matched-budget-2026-12-06/README.md): 64 fresh Can sources, a common 24,000-transition cap and matched MLP/BCE fitting. One action label per state 56.25%, three actions 53.125%; three-minus-one −3.125 pp [−9.375, +3.125]. No established branch-depth benefit at this cap. This is a tradeoff with state breadth, not a test of the new paired relative target.

### Did adaptive optimization itself help?

[Continuous Can correction](../continuous-geometry-2026-11-01/INTERPRETATION.md): 64 fresh sources × eight futures, one scalar correction. Grid5/Uniform37/CEM37 success 67.97/70.12/70.31%, versus nominal 56.05%. CEM minus equal-budget uniform +0.20 pp [−1.95, +2.15]. Useful corrections were found, but no adaptive-search advantage was established. This limited scalar study is separate from the fixed GTDynamics refinement bank.

### Other material to retain without crowding the talk

The full fresh64 method/family table, original seven-score studies including the 1,024-source replication, original geometry result, old32 candidate curve, and exploratory family-gate diagnostic remain linked in the [research plan](../../RESEARCH_PLAN.md). Secondary favorable slices do not replace the original primaries. The endpoint relative-versus-absolute signal is exploratory/unadjusted and is not a headline result.

### Verification and sample size

Saved-state and candidate-order replay checks, exact recorded commands, frozen model/source identities, causal inputs, duplicate handling, pre-outcome choice locks and independent statistical reconstruction underpin the reported studies. The latest fresh64 result includes a passed unchanged Linux audit and independently checked downloaded records. The teammate H3 summary has independently reproduced episode arithmetic; its external raw trajectories/model execution were not independently recertified during integration. More nested futures improve conditional estimates but do not turn 64 or 128 source states into thousands of independent samples. Null findings are not proofs of equivalence.

## Latest teammate work and selection rationale

GitHub main and all remote branches were checked on December 7. The latest scientific additions are `f8767ac` and `99c9c15`, the fresh 128-episode H3 replication and its reproducible summary. They are already incorporated in main at the evidence snapshot `fbfa1d6`. Older H2 and timing branches contain the same scientific result blobs already in main; no additional unmerged result was found. PRs #2–#4 were already merged. See [check receipt](teammate-update-check.json).

H3 is chosen because it puts a positive result and its limit in the same paired experiment. The full actor bank is chosen because it diagnoses opportunity rather than only ranking method averages. Fresh64 is chosen because it is the honest independent test of our latest intervention. The size curve completes the action-search question without adding new simulations. Smaller or more favorable older cohorts remain visible in backup and in the research record.
