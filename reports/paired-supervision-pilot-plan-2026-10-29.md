# Draft paired supervision pilot plan

The question is whether directly supervising action differences improves the current detector's choice of corrections at new states. The key comparison uses identical models and identical branch outcomes, changing only an additional loss on action effects. This is a bounded mechanism study. It is not a launch protocol or evidence that paired supervision will succeed.

## What changes from the earlier critic

The earlier constructive critic already used same-state branches and a pairwise loss. Its 256 training states supplied three policy-sampled chunks and one realized outcome per chunk. Only 121 training states had differing outcomes. Both the BCE-only and pairwise ensembles reached perfect training pair accuracy; test pair accuracy was 46.2% and 49.0%. The pairwise method's gated success matched nominal at 79/128. See the [original experiment](constructive-critic-2026-10-28/README.md) and [diagnosis](constructive-critic-diagnosis-2026-10-29/README.md).

| Element | Earlier constructive critic | Proposed pilot |
|---|---|---|
| Action family | Nominal plus two policy samples | Five points on the existing smooth, bounded world-x correction map |
| Outcome measurement | One future continuation per candidate | Eight independent continuation streams, paired across corrections |
| Learned model | MLP fitted from scratch, two adjacent observations | Adapt the current temporal detector, with the same causal history and absolute commands in every training arm |
| Additional supervision | Hard success/failure pair preferences | Measured success-frequency differences relative to nominal, including zeros and negative effects |
| Training control | Final checkpoint after 2,000 updates | Matched development-selected stopping, including the unchanged initialization |
| Main comparison | Gated pairwise critic versus nominal | Additional action-difference loss versus pointwise branch training on identical data |
| Selection rule | Validation-tuned disagreement penalty and threshold | Ungated argmax over the same five corrections, with nominal available |

These changes make the new experiment different from the historical run, but do not identify which historical change would explain a different result. The causal comparison about the added loss is within the new matched experiment. The proposed 128 adaptation states are fewer than the old 256 training states; this is not a claim to cure overfitting by increasing the number of independent contexts. All new arms inherit the same natural-rollout pretraining.

## Keep the intervention mechanism fixed

Use the current Can task, robot, frozen diffusion policy, friction condition, intervention at step 40, eight-command execution window and deadline at step 400. One chunk may change; the original policy then resumes. The policy's original training algorithm is not part of this target's definition.

For command j from 1 through 8, add `0.01 * z * sin²(pi*j/9)` meters to its world-x position, with `z` in `{0, -1, -0.5, +0.5, +1}`. Preserve rotations and gripper commands. Zero exactly reproduces nominal. This is a grid over one declared continuous parameterization; it neither introduces an unrelated action bank nor establishes general continuous optimization.

Keep the existing 127-feature layout, normalization buffers and causal query history through step 40. Only the proposed chunk at the current query changes. Do not add contact observations, relative-command inputs, auxiliary future prediction or a new search algorithm in this pilot. The later relative-command representation study should be a separate controlled factor if warranted.

## Outcome data and splits

| Role | Independent source episodes | Corrections | Future streams | Branch continuations |
|---|---:|---:|---:|---:|
| Adaptation training | 128 | 5 | 8 | 5,120 |
| Checkpoint selection | 32 | 5 | 8 | 1,280 |
| Fresh evaluation | 64 | 5 | 8 | 2,560 |
| Total | 224 | | | 8,960 |

Eight repeats measure variation rather than precisely determining every action value. Each source and all its candidates, prefixes and future streams belong to one split. Allocate fresh episode IDs after checking the existing seed registry; previously examined states, including 27116, are excluded from evaluation. The checkpoint-selection states are development data, not another test.

Restore the same full snapshot for every correction. Within each repetition, use common future policy/environment random streams; across repetitions, use independent streams. Common randomness preserves a paired comparison but does not guarantee variance reduction. Log the observed paired variance and covariance. Different branches may produce different histories and therefore different policy responses even under a shared random stream.

Store every candidate input and realized outcome. Do not retain only mixed-outcome, high-margin or apparently improvable states. Record early-completion exclusions at step 40 separately from collection failures; use a fixed allocated cohort with no replacement selected from outcomes. Counts above are ceilings if episodes finish before the decision. Report utility both for the whole allocated cohort, assigning already-successful episodes the same success in all methods, and for eligible states. All eligible sources must complete their planned branches before a final comparison.

Training and development collection come first. Report split-half stability of estimated effects, all-tie frequency and within-source variation before fitting. If these measurements expose an execution defect, repair it before interpreting labels. If the signal is too weak to support the pilot, preserve the finding and revise the plan explicitly before test collection; do not search radii, phases or cohorts until an effect appears.

## Matched training arms

| Arm | Adaptation labels | Objective | Role |
|---|---|---|---|
| F | None | Existing frozen temporal detector | Historical behavior reference |
| N | Nominal outcomes only, on the same adaptation states | Pointwise BCE | Checks what additional nominal data and fine-tuning achieve |
| B | All five corrections and all repeats | Pointwise BCE | Matched branch-data control |
| P | Exactly the same data as B | The same BCE plus action-difference loss | Proposed supervision change |

For each of the three existing model members, clone the same corresponding frozen checkpoint into N, B and P. Keep architecture, normalization, optimizer settings, initialization, source minibatch order and stopping rule matched. All three see the same pre-action input information; the nominal-only arm receives fewer distinct outcome labels for gradient updates. N still uses the common branch-based development criterion for checkpoint selection, so it is not an entirely natural-only learning pipeline. F is the unchanged natural-training reference.

**P versus B isolates the added objective.** Both already receive alternative-action outcomes. A B-versus-N difference combines intervention coverage and extra labels; it cannot establish equal-cost data efficiency or the unique benefit of pairing. An equal-budget allocation study of natural episodes, isolated interventions and grouped branches remains a subsequent H2 experiment. F is a reference, not the matched objective control.

Let `pθ(h,A)` denote sigmoid of the negative failure logit. It is the model's success estimate, not an assumed calibrated probability. For source i and correction c, compute

`d̄(i,c) = mean_r [y(i,c,r) − y(i,nominal,r)]`.

Use the additional loss

`L_delta = mean_i mean_(c≠nominal) [(pθ(h_i,A_c) − pθ(h_i,A_0)) − d̄(i,c)]²`.

P minimizes `L_BCE + L_delta`; B minimizes `L_BCE`. The proposed coefficient is fixed at one before collection. BCE averages over candidates and repeats within each source, then over sources. The difference loss equally weights all sources and four non-nominal corrections, including empirical ties. Use success outcomes consistently when converting the existing failure logits. No direction is declared correct solely because it won one continuation.

This target is a different emphasis on the same branch information, not additional information unavailable to B. Under ideal prediction both objectives can have the same solution; the experiment tests finite-data learning and generalization. A zero measured difference is noisy, not proof of true equality. Repeated outcomes estimate effects at a full simulator snapshot, while the model sees only its declared history; hidden-state ambiguity can remain.

Proposed training defaults are AdamW, learning rate 1e-4, weight decay 1e-3, batches of 16 sources, at most 50 epochs and patience eight. Select each member using the same development action-difference MSE for N, B and P, including epoch zero and preferring the earlier checkpoint on exact ties. Save every selected receipt and learning curve. These defaults require finite-loss and gradient checks before the run; do not silently change them after test outcomes. Ensemble aggregation remains mean negative failure logit, as in the current pilot. Separately report mean probability-difference errors; do not substitute their aggregation for the declared selector after evaluation.

## Evaluation that separates ranking from useful intervention

Freeze selected weights, score aggregation and the complete protocol before collecting fresh evaluation outcomes. Save each model's choices before their outcomes are available. A model chooses one correction per source, which is evaluated over all eight futures. Exact ties use the fixed order `0, -1, -0.5, +0.5, +1`, including for the development-selected constant rule. No uncertainty gate is fitted in this round.

**Primary contrast:** P minus B in source-averaged terminal success on the 64 fresh allocated episodes. Report the paired difference and its 95% source-cluster bootstrap interval, retaining all repeated outcomes together. The scientific sample is 64 independent episodes, not 512 independent states or three independent ensemble experiments. Training-seed variation is reported separately; the episode interval is conditional on the fitted models.

Report three connected outcomes:

1. **Action-effect prediction:** difference MSE on every eligible state and non-nominal correction, with a paired P-minus-B comparison. Report within-state concordance descriptively with tie treatment and the informative-state denominator; empirical orderings from eight repeats remain uncertain. This prevents a natural failure AUROC improvement from being mistaken for an action-ranking improvement.
2. **Decision utility:** P versus B, nominal, F and N; report rescues, lost successes, replacement rate, per-source effects and member-specific behavior. Evaluate uniform expected success, always-negative-full, and one constant correction chosen using development outcomes only. All use the same measured candidate outcomes, so they require no additional rollouts. Beating nominal but not a constant rule does not establish useful context-dependent choices.
3. **Measurement reliability:** split the eight evaluation streams into two predeclared halves. Select the empirical best correction using one half, evaluate it on the other, then reverse roles and average. This privileged simulator-assisted diagnostic tests how well observed advantages repeat; it is not a deployable selector or a true-Q oracle. Also report the realized hindsight maximum as an explicitly optimistic descriptive reference. Neither is used to select the learned models or filter states.

Primary learned-model decisions use no evaluation outcomes; all eight futures estimate their utility. The outcome-selected diagnostic uses disjoint halves only for its own choice/evaluation. Do not use a test-best action as both the claimed target and the evaluation of that same choice. Record natural failure metrics on nominal branches as a separate capability.

## Interpretations and next decisions

| Observation | What it would support |
|---|---|
| B and P improve over the references, without a clear P-over-B benefit | Intervention outcome data may be useful; the explicit difference loss has not shown added value. Equal-cost data benefit remains untested. |
| P improves held-out difference estimates but not selected success | Better action-effect prediction has not yet produced useful intervention. |
| P improves over B, nominal and the development-selected constant rule, with consistent ranking evidence | Evidence for this supervision choice within this action family and policy. A fresh replication would precede stronger claims. |
| Training ranking improves but development/test performance does not | Generalization remains the problem; more epochs are not a demonstrated remedy. |
| Repeated effects are noisy or the split-half selector does not improve | The measurement remains inconclusive about usable headroom; do not declare the whole framework invalid or tune on these test states. |
| Intervals remain broad | Report the direction and uncertainty; the pilot has not established that the ranking problem is fixed. |

The primary comparison is fixed even if a secondary baseline looks better. Report all planned arms and every loss of nominal success. This one-dimensional study does not establish generalization to a new action family, task, policy, optimal controller or adaptive CEM search. Those are later questions.

## Cluster execution budget

Prioritize CPU simulation on ICE, initially 16 concurrent workers, preferably through small shards that can be scheduled separately. Consider 32 workers if the queue and allocation allow an earlier completion; no resource availability is assumed. Keep a source's branches and replay checks on the same worker, balance splits across hosts, limit numerical-library threads, and preserve source/protocol/environment hashes. The tiny detector fits do not justify reserving an H200 for this first version.

The previous local run completed 175 terminal executions in 380 seconds using four workers. A linear planning estimate is approximately 22 CPU-hours for 8,960 continuations, or about 1.4 hours at 16 equally fast workers. Source construction, replay/order checks, setup, longer failed trajectories and hardware differences make this optimistic. Plan a four-hour compute allocation, with an initial cluster throughput check and explicit reserved time for training, audit and reporting. Queue time is separate. Cap terminal executions at 11,000 including checks; record source-prefix transitions and actual CPU-hours separately. If the measured rate cannot fit the cap/deadline, revise the allocation before the full run rather than silently reduce the final cohort.

Recheck zero-correction equivalence, scored/executed coordinates, source/history isolation and reversed evaluation order. Persist completed source groups and refuse a resume with changed model, source or protocol hashes. Record failures without replacing their source IDs. Do not start test collection until the method and selection receipts are frozen.

## Literature and relationship to the proposal

The original proposal distinguishes prediction evaluation, intervention supervision and transfer. This pilot addresses a narrow supervision question and the prediction-to-decision interface; it does not complete H1, the equal-budget H2 allocation comparison, or H3.

FIERCE Section III-C already describes repeated same-state branches and an action-ranking loss, and explicitly distinguishes natural outcome labels from causal action attribution. Its discussion also separates reported prediction/RL results from alternative-action ranking validity. Our comparison therefore concerns evidence and mechanism in this pipeline, not priority for the idea of paired supervision. The continuous difference target above is our proposed pilot objective, not a claimed reproduction of FIERCE's ranking loss. [FIERCE](https://arxiv.org/html/2609.18651v1#S3.SS3)

The user authorized execution on October 29. The [execution record](paired-supervision-2026-10-29/README.md) contains the concrete allocation, checks, resource decisions and launch status; this document retains the agreed scientific design.
