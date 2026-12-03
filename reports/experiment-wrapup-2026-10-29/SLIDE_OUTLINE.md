# Experimental results for the project presentation

Snapshot: October 29, 2026, after completion and independent verification of the paired-supervision pilot. Experiment work is paused at the user's request.

Use slides 1–9 as the main experiment section. Slides A–D are optional backup material. **On-slide text** is ready to paste into PowerPoint; **Presenter notes** supply interpretation and qualifications. There is no background section. All percentages below are success rates unless labeled otherwise; “pp” means percentage points. Intervals are 95% bootstrap intervals, conditional on the fitted models.

## Slide 1 — Simulation and intervention protocol

**On-slide text**

- Task: robosuite / MuJoCo PickPlaceCan with a Franka Panda.
- Policy: a frozen Diffusion Policy checkpoint using low-dimensional observations.
- Challenging condition: gripper contact friction scaled to 0.07 of the default value.
- At 2 seconds, replace one 8-command action chunk lasting 0.4 seconds, then resume the same policy.
- Compare branches from the same saved simulator state; task deadline is 20 seconds.

Caption: Actual simulation, outcome-selected illustration from an earlier pilot. This example demonstrates the branching procedure, not the latest method's performance.

**Presenter notes**

The policy is held fixed while the detector or action-selection rule changes. Later paired-supervision training updates the scoring model, not the robot policy. We separate two questions: whether a score predicts eventual failure under natural policy execution, and whether it selects a better intervention from the same state. An illustrative rescue is not evidence that the selector generally works.

**Figure:** `figures/can_branching_illustration.png`. Its caption already identifies the example as illustrative. Keep that caption when pasting.

**Sources:** [Diffusion Policy paper](https://arxiv.org/abs/2303.04137); [local protocol](../presentation-detector-2026-10-29/README.md); [simulation image receipt](../presentation-detector-2026-10-29/demo/receipt.json).

## Slide 2 — Failure prediction baselines

**On-slide text**

| Method | Information used / supervision |
|---|---|
| Diffusion loss | Policy denoising error; Diff-DAgger scoring adaptation |
| RND | Novelty score trained on successful rollouts |
| logpZO | Released FAIL-Detect transformed-observation score |
| State MLP | Observation history and time; terminal success/failure labels |
| State + action MLP | Also includes the proposed action chunk |
| Temporal GRU | Causal observation/action history; terminal labels |
| Predictive GRU | Same GRU plus auxiliary future-state prediction during training |

- Supervised split: 1,024 training / 128 selection / 128 calibration / 256 test episodes.
- Primary matched comparison: predictive GRU versus temporal GRU.
- Baseline groups have different training data; this is not a full reproduction of the referenced papers.

**Presenter notes**

RND and logpZO use released FAIL-Detect networks/wrappers with local checkpoints: 59 successful nominal-friction training rollouts, 20 successful selection rollouts, 600 updates and three initialization seeds. The supervised detectors receive mixed success/failure rollouts from the challenging friction condition. Differences therefore include data volume, labels and training distribution, not just algorithms.

The diffusion-loss implementation uses 100 denoising draws; we do not reproduce Diff-DAgger's interactive expert-query and policy-training loop. The released logpZO wrapper returns a transformed-observation squared norm, not an exact log likelihood. Our calibration targets a pointwise false-alarm rate; it is not the full FAIL-Detect sequential conformal pipeline. Future observations are training targets for the predictive model and are unavailable at inference. The GRU comparison holds architecture, data, initialization seeds and training procedure matched while changing the auxiliary objective.

**Sources:** [local reading and implementation guide](../presentation-detector-2026-10-29/README.md); [FAIL-Detect](https://arxiv.org/abs/2503.08558); [Diff-DAgger](https://arxiv.org/abs/2410.14868). See Slide D for adaptation boundaries.

## Slide 3 — Early failure prediction remains modest

**On-slide text**

Prediction at 2 seconds, evaluated on 256 fresh natural policy episodes.

| Method | Failure AUROC | 95% interval |
|---|---:|---:|
| Diffusion loss | 0.520 | [0.446, 0.595] |
| RND | 0.500 | [0.427, 0.574] |
| logpZO | 0.521 | [0.448, 0.594] |
| State MLP | 0.624 | [0.551, 0.698] |
| State + action MLP | 0.617 | [0.542, 0.690] |
| Temporal GRU | 0.632 | [0.562, 0.705] |
| Predictive GRU | 0.638 | [0.567, 0.712] |

**Predictive − temporal: +0.0056 AUROC [−0.0145, +0.0246].**

Auxiliary prediction did not establish an improvement over the matched temporal baseline.

**Presenter notes**

AUROC measures discrimination between eventual failures and successes; 0.5 corresponds to chance ordering. The test cohort contains 97 failures and 159 successes. All 256 episodes reach this primary measurement point. Supervised models show some useful discrimination, but the predictive objective's incremental benefit is uncertain. At the calibrated threshold, predictive-GRU failure recall is 38.1% with an observed 11.9% false-alarm rate. AUROC alone does not measure whether changing an action will help.

Later milestones are secondary. At 6 seconds, 144 episodes have already succeeded and 112 remain eligible; these are exclusions due to early completion, not missing collection. Do not substitute later, easier detection for the primary early prediction result.

**Figure:** `figures/early_failure_prediction.png` or its vector PDF. Use the chart instead of the table if slide space is limited.

**Source:** [verified natural-detection results](../presentation-detector-2026-10-29/RESULTS.md).

## Slide 4 — Exploratory selection among policy samples

**On-slide text**

- Fresh cohort: 256 states, with nominal action plus two new samples from the same policy.
- The seven frozen detector scores select one chunk; no retraining or test-time threshold tuning.
- One realized continuation is measured for each candidate.

| Selector | Success |
|---|---:|
| Nominal policy | 57.03% |
| Uniform random, expected | 55.99% |
| Temporal GRU, ungated | 62.50% |
| Predictive GRU, ungated | 62.89% |

**Predictive versus nominal: +5.86 pp [+0.39, +11.33]; 32 rescues and 17 lost successes.**

Exploratory evidence of action-selection utility within this sampled candidate bank.

**Presenter notes**

“Ungated” means choosing the highest-scored candidate at every designated decision point; it does not require a preceding failure alarm. The predictive-versus-temporal difference is only +0.39 pp [−1.56, +2.34], so this result does not establish an advantage from auxiliary prediction. It also does not validate continuous action optimization, more general candidate generation, or stable per-action success probabilities. Each candidate has only one sampled future.

This exploratory study followed the natural-detection findings, so it should be labeled exploratory. The cohort and candidate mechanism differ from the latest paired-supervision pilot; do not compare their absolute success rates as a before/after training gain. State MLP and logpZO cannot distinguish candidate actions in this implementation and serve as exact-tie controls. Full results appear in Slide B.

**Figure:** `figures/exploratory_policy_samples.png` or PDF, showing all seven ungated comparisons with paired intervals.

**Source:** [verified exploratory action-utility results](../presentation-action-utility-2026-10-29/RESULTS.md).

## Slide 5 — A defined correction family exposes a ranking problem

**On-slide text**

Replace a collection of unrelated modifications with five values on one continuous correction map:

**Δx(j, z) = 0.01 m × z × sin²(πj / 9)**

- Commands j = 1,…,8; correction values z ∈ {−1, −0.5, 0, +0.5, +1}.
- Modify only world-x position; retain all other commanded components.
- In an 8-state development pilot, the frozen ensemble selected full negative-x correction in every state.
- Selected and nominal each succeeded in 52/64 futures, with 10 rescues and 10 lost successes.
- Existing-data checks found no tested sign, unit, feature-construction or normalization discrepancy.

**Presenter notes**

This is a deliberately restricted one-dimensional mechanism study. Five grid values sample a continuous action-chunk correction map; we have not yet demonstrated a continuous optimizer. The correction magnitude is bounded by 1 cm per command, with a sampled maximum of approximately 9.7 mm.

There are eight independent source states and eight nested futures per state, not 64 independent source states. Individual ensemble members disagreed about preferred corrections. In a separate score-only check over 256 natural histories, the ensemble chose full negative x on 218 histories and members disagreed on 135. Thus “always negative” describes the small pilot, not every possible input.

The audit weakens several implementation-error explanations. It does not identify a unique training cause: natural state/action correlations, representation limitations and weak action-effect learning remain possible explanations. This motivated a matched supervision test rather than simply enlarging the search.

**Figure:** `figures/correction_family.png` or PDF. These curves show the prescribed command modification, not measured robot trajectories.

**Sources:** [prospective score-selection pilot](../score-selection-pilot-2026-10-29/RESULTS.md); [existing-data diagnosis](../score-diagnosis-2026-10-29/README.md).

## Slide 6 — Paired supervision on identical branch data

**On-slide text**

- Data: 128 training / 32 selection / 64 fresh test source states.
- At each state: five corrections × eight matched stochastic continuation futures.
- Total: 8,960 main branch rollouts; the test has 64 independent states and 512 nested futures.

| Arm | Training objective |
|---|---|
| F | Frozen temporal detector |
| N | Adapt using nominal-action success/failure labels |
| B | Binary cross-entropy on all branch outcomes |
| P | Same branch data and BCE, plus measured action-success-difference loss |

**Primary question: Does P improve action selection over B?**

Architecture, normalization, initialization and selection rules are held fixed. Test choices are locked before outcomes are collected.

**Presenter notes**

For P, the additional squared-error term matches predicted success differences p(s,a) − p(s,a₀) to measured differences q̂(s,a) − q̂(s,a₀), where q̂ is the success fraction across eight matched futures. The coefficient is fixed at one. Both benefits and harms relative to nominal are retained. B and P use identical branch labels, so their contrast isolates the extra difference objective within this training setup.

N uses nominal training labels but the same branch-based validation rule; it is not a purely natural-data pipeline. N versus B also changes label quantity and action coverage. Model selection uses the 32 selection states, includes the parent checkpoint at epoch zero, and freezes before fresh test collection. Three ensemble members use seeds 11, 22 and 33. All allocated sources were eligible; none were silently dropped. The completed cluster run used 32 CPUs and no GPU and took 2 h 22 min.

This differs from the earlier MLP critic through temporal features, a single correction map, repeated continuation measurements and the matched B/P loss comparison. Paired supervision itself is not a new idea introduced by this pilot.

**Source:** [paired-supervision protocol and results](../paired-supervision-2026-10-29/RESULTS.md).

## Slide 7 — Paired supervision leaves test choices unchanged

**On-slide text**

| Method | Test success |
|---|---:|
| Nominal policy | 61.13% |
| Frozen detector F | 61.72% |
| Nominal-label adaptation N | 60.16% |
| Branch BCE B | 60.16% |
| BCE + paired loss P | 60.16% |

- **P and B select the same correction at all 64 test states:** full negative x at 63 states and full positive x at one.
- **P − B = 0 pp** on this cohort; the empirical paired interval is [0, 0].
- P versus nominal: **−0.98 pp [−9.57, +7.81]**, with **75 rescued and 80 lost futures**.

The added paired loss did not improve held-out action selection in this pilot. Identical observed choices do not prove population equivalence.

**Presenter notes**

The zero-width P-minus-B bootstrap interval follows from identical observed choices. It does not prove that the methods are equivalent in the population. Their trained weights differ, so this is not accidental checkpoint reuse. Rescues and losses count nested futures; intervals resample whole source states.

The measured action-difference MSE is 0.116030 for B and 0.116055 for P; lower is better. Its P-minus-B interval includes zero. Mean training action-difference MSE also changes very little, from 0.103579 initially to 0.103168 for B and 0.103152 for P. The data do not establish that the added objective successfully learned the desired action effects, or which component prevented it. N and B happen to have the same overall success rate, but their choices and outcomes are not identical.

**Figure:** `figures/paired_supervision_comparison.png` or PDF includes all learned and diagnostic controls. Distinguish the orange simulator controls when explaining it.

**Sources:** [paired-supervision interpretation](../paired-supervision-2026-10-29/RESULTS.md); [independent verification](../paired-supervision-2026-10-29/independent-verification.json).

## Slide 8 — Additional simulation outcomes identify better choices

**On-slide text**

Same 64 test states and the same five corrections:

| Control | Success |
|---|---:|
| Nominal policy | 61.13% |
| Uniform random, expected | 58.09% |
| Always full negative x | 60.16% |
| Split-half simulator selector | 72.66% |
| Realized hindsight (optimistic) | 83.98% |

- Split-half selection chooses with four futures and evaluates on the other four, then swaps the halves.
- Versus nominal: **+11.52 pp [+5.66, +17.97]**, with **74 rescued and 15 lost futures**.
- Useful distinctions exist within this correction family, but the learned selectors have not captured this benefit.
- Both simulator controls require test-state outcomes; they are not deployable learned selectors.

**Presenter notes**

The split-half control requires additional simulator outcomes at the test state. It is a privileged diagnostic, not a deployable learned selector. The evaluation futures are separate from the futures used to choose that action, which is more informative than choosing and reporting on exactly the same outcomes. Both directions are averaged, with uncertainty clustered by source state.

Realized hindsight chooses using the same eight futures on which it is scored. Its 83.98% is an optimistic realized ceiling and not an attainable success probability estimate for a learned controller. Neither control proves that the available model inputs and representation are sufficient to predict the best correction. Together they help distinguish an unhelpful action family from an unhelpful learned ranking.

**Figure:** Reuse the comparison figure from Slide 7 if desired. Keep the privileged-control labels visible.

**Source:** [complete paired-supervision controls](../paired-supervision-2026-10-29/RESULTS.md).

## Slide 9 — Initial findings and remaining questions

**On-slide text**

- **Prediction:** early natural failure discrimination is modest; auxiliary future prediction adds no established benefit.
- **Use of predictions:** frozen scores improve policy-sample selection in one exploratory cohort, but this does not establish general action-ranking ability.
- **Supervision:** matched paired supervision does not improve selection within the structured correction family.
- **Mechanism:** extra simulator outcomes support better choices within that family; learning the relevant action differences remains unresolved.

Scope: one task, one frozen policy, one friction condition, and limited action families. The latest evaluation has 64 independent test states.

Future questions: Can relative-action features or a better-trained action-effect objective produce reliable rankings? Does any improvement transfer to fresh tasks and policies?

**Presenter notes**

These are initial results and a working evaluation framework, not a completed method with established generalization. Failure prediction and intervention utility are evaluated separately. The current policy happens to be imitation-trained, but the comparisons treat it as a fixed behavior generator; they do not establish claims about optimal policies or all training methods. Candidate sampling is only one tested intervention mechanism. The structured correction study begins to separate intervention construction from drawing more samples from the policy.

The earlier positive result and the latest negative result involve different cohorts and action families; they do not by themselves establish a causal interaction between candidate mechanism and score quality. More simulation alone is not yet justified as the remedy for the learned-ranking failure. Research execution is paused; the future questions here are proposed directions, not additional completed or scheduled experiments.

**Sources:** the three main reports cited above and [the research progress record](../../RESEARCH_PROGRESS.md).

## Backup A — Earlier critic and mechanism checks

**On-slide text**

| Study | Main result | Interpretation |
|---|---|---|
| Earlier action critic, 128 fresh test states | Nominal 61.7%; gated paired critic 61.7%; Δ 0 pp [−6.25, +6.25] | 8 rescues and 8 losses; paired supervision alone was already insufficient in this setup |
| Four-state correction exploration | Privileged selection 20/32 futures versus nominal 18/32 | Engineering / mechanism pilot, too small for a population claim |
| Eight-state frozen-score pilot | Selected 52/64 futures versus nominal 52/64 | Strong directional preference, no net benefit |
| Existing-data implementation audit | No tested sign, unit or normalization discrepancy | Training and representation explanations remain open |

**Presenter notes**

The earlier critic used 256 training states × three policy samples × one realized future, 64 validation states and 128 test states. It was an MLP trained on branch/ranking information. This is why the latest study should not be presented as the first learned or paired critic. The interventions, representations and continuation measurements differ, so historical comparisons do not isolate any single change.

The four-state correction pilot used eight discovery futures and eight fresh evaluation futures per state. Its rescue/loss counts on the fresh futures were 4/2. The eight-state pilot's counts were 10/10. These small development studies are not pooled into the latest held-out cohort.

**Sources:** [earlier critic](../constructive-critic-2026-10-28/RESULTS.md); [mechanism pilot](../mechanism-pilot-2026-10-29/RESULTS.md); [score-selection pilot](../score-selection-pilot-2026-10-29/RESULTS.md).

## Backup B — All seven policy-sample selection results

**On-slide text**

Exploratory cohort: 256 states, three policy-generated candidates, one future per candidate.

| Score | Ungated success | Gated success | Ungated rescues / losses |
|---|---:|---:|---:|
| Diffusion loss | 57.81% | 57.42% | 21 / 19 |
| RND | 58.59% | 56.64% | 28 / 24 |
| logpZO | 57.03% | 57.03% | 0 / 0 |
| State MLP | 57.03% | 57.03% | 0 / 0 |
| State + action MLP | 61.72% | 58.59% | 31 / 19 |
| Temporal GRU | 62.50% | 58.98% | 34 / 20 |
| Predictive GRU | 62.89% | 59.38% | 32 / 17 |

Nominal 57.03%; uniform expected 55.99%; realized hindsight 78.13%.

**Presenter notes**

Gates reuse thresholds from natural failure-detection calibration, rather than optimizing intervention utility. logpZO and State MLP are action-invariant in this evaluation, so nominal wins their exact ties. There are 116 mixed-outcome candidate banks. Within-state concordance is 0.634 for predictive GRU and 0.625 for temporal GRU, with the same one-future measurement limitation. The figure associated with Slide 4 gives paired intervals for all ungated gains.

**Source:** [exploratory action-utility report](../presentation-action-utility-2026-10-29/RESULTS.md).

## Backup C — All paired-supervision controls

**On-slide text**

64 independent states; eight matched futures per state. Intervals below are paired success differences from nominal.

| Method | Success | Δ nominal, pp [95% interval] | Rescued / lost futures |
|---|---:|---:|---:|
| Nominal | 61.13% | 0.00 | 0 / 0 |
| F | 61.72% | +0.59 [−7.81, +9.18] | 75 / 72 |
| N | 60.16% | −0.98 [−9.57, +7.81] | 72 / 77 |
| B | 60.16% | −0.98 [−9.57, +7.81] | 75 / 80 |
| P | 60.16% | −0.98 [−9.57, +7.81] | 75 / 80 |
| Uniform expected | 58.09% | −3.05 [−7.30, +1.41] | 51.2 / 66.8 expected |
| Always full negative x | 60.16% | −0.98 [−9.57, +7.81] | 75 / 80 |
| Development-selected constant | 61.13% | 0.00 | 0 / 0 |
| Split-half simulator | 72.66% | +11.52 [+5.66, +17.97] | 74 / 15 |
| Realized hindsight (optimistic) | 83.98% | +22.85 [+17.19, +28.91] | 117 / 0 |

**Presenter notes**

The development-selected constant is nominal, chosen before test evaluation. Uniform results average all five choices, hence fractional expected rescue/loss counts. P and B choose full positive x on one state; on that state its eight observed outcomes equal full negative x. Their matching aggregate success with the always-negative control does not mean their choice rule is literally identical everywhere.

Action-pair concordance is 58.97% (F), 55.41% (N), 54.66% (B), and 55.57% (P), using 55 informative states and 436 action pairs with unequal empirical success means. Nine states have tied empirical means for every action and remain in the success analysis. No claim is made that eight-future estimates reveal the true action ordering without noise.

**Source:** [complete results and independent audit](../paired-supervision-2026-10-29/RESULTS.md).

## Backup D — Paper references and adaptation limits

**On-slide text**

- **Diffusion Policy: Visuomotor Policy Learning via Action Diffusion** — source of the frozen base policy. [Paper](https://arxiv.org/abs/2303.04137)
- **Can We Detect Failures Without Failure Data?** / **FAIL-Detect** — source of released RND/logpZO components; locally trained checkpoints and pointwise evaluation here. [Paper](https://arxiv.org/abs/2503.08558)
- **Diff-DAgger: Uncertainty Estimation with Diffusion Policy for Robotic Manipulation** — diffusion-loss scoring adaptation; no interactive DAgger loop here. [Paper](https://arxiv.org/abs/2410.14868)
- **Foresight: Failure Detection for Long-Horizon Robotic Manipulation with Action-Conditioned World Model Latents** — conceptual reference for predictive representations; not reproduced. [Paper](https://arxiv.org/abs/2606.23085)
- **FIERCE: From Generalist Robot Policies to Fast Specialists via Progress-Failure Feedback** — reference for evaluator-driven policy refinement; not a numerical baseline in these experiments. [Paper](https://arxiv.org/abs/2609.18651)

**Presenter notes**

The matched MLP/GRU controls and paired-supervision ablation are local experiments. They are not official performance numbers for these papers. Our predictive GRU with an auxiliary state-change target does not reproduce Foresight's world-model representation or FIERCE's joint evaluator and policy-refinement procedure. STAC and Sentinel are not among the seven tested methods.

**Sources:** linked primary papers and the local implementation reports.
